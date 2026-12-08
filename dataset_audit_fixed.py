from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import quote
import hashlib, json, shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

DATA = Path('cic_data'); DATA.mkdir(exist_ok=True)
OUT = Path('audit_results'); OUT.mkdir(exist_ok=True)
FILES = ['Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv', 'Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv']
BASE = 'https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/'
LABELS = {'benign':'Benign','ddos attacks-loic-http':'LOIC-HTTP','ddos attack-hoic':'HOIC','ddos attack-loic-udp':'LOIC-UDP'}
EXCLUDE = {'label','timestamp','flow id','src ip','dst ip','source ip','destination ip','src port','dst port','source port','destination port','protocol'}

def acquire(name):
    p=DATA/name; url=BASE+quote('Processed Traffic Data for ML Algorithms/'+name)
    if not p.exists():
        print(f'Downloading {name}', flush=True)
        with requests.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with p.with_suffix('.part').open('wb') as f:
                total = int(r.headers.get('Content-Length', 0))
                downloaded = 0
                for b in r.iter_content(1024*1024):
                    f.write(b)
                    downloaded += len(b)
                    if total:
                        print(f'\rDownloaded {downloaded / 1024**2:.0f} / {total / 1024**2:.0f} MiB ({downloaded / total:.1%})', end='', flush=True)
                print(flush=True)
        p.with_suffix('.part').rename(p)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return p,dict(file=name,url=url,bytes=p.stat().st_size,sha256=h.hexdigest(),audit_utc=datetime.now(timezone.utc).isoformat())

def normalized_columns(df):
    df.columns=df.columns.str.strip().str.lower()
    return df

def audit():
    paths=[]; manifest=[]; schemas=[]
    for name in FILES:
        p,m=acquire(name); paths.append(p); manifest.append(m)
        schemas.append(list(normalized_columns(pd.read_csv(p,nrows=0)).columns))
    common=sorted(set.intersection(*(set(s) for s in schemas))-EXCLUDE)
    pd.DataFrame({'feature':common}).to_csv(OUT/'candidate_features.csv',index=False)
    counts=Counter(); quality=Counter(); blocks=Counter(); raw_labels=Counter(); feature_quality=Counter(); hashes=[]
    for p,m,schema in zip(paths,manifest,schemas):
        print(f'Analyzing {p.name}', flush=True)
        n=0
        for chunk in pd.read_csv(p,chunksize=50000,dtype=str,low_memory=False):
            chunk=normalized_columns(chunk); n+=len(chunk)
            raw=chunk['label'].fillna('<MISSING>').str.strip(); raw_labels.update((p.name,x) for x in raw)
            labels=raw.str.lower().map(LABELS).fillna('UNMAPPED: '+raw)
            counts.update((p.name,x) for x in labels)
            repeated=raw.str.lower().eq('label'); quality[p.name,'repeated_header_rows']+=int(repeated.sum())
            quality[p.name,'rows_with_missing_cells']+=int(chunk.isna().any(axis=1).sum())
            numeric=chunk[common].apply(pd.to_numeric,errors='coerce')
            inf=np.isinf(numeric); invalid=numeric.isna() & chunk[common].notna()
            quality[p.name,'rows_with_infinite_features']+=int(inf.any(axis=1).sum())
            quality[p.name,'rows_with_nonnumeric_features']+=int(invalid.any(axis=1).sum())
            for k,frame in [('missing',chunk[common].isna()),('infinite',inf),('nonnumeric',invalid)]:
                for col,v in frame.sum().items(): feature_quality[p.name,col,k]+=int(v)
            timestamp=pd.to_datetime(chunk['timestamp'],format='mixed',dayfirst=True,errors='coerce')
            quality[p.name,'unparseable_timestamps']+=int(timestamp.isna().sum())
            for width in [2,5,10]:
                temp=pd.DataFrame({'block':timestamp.dt.floor(f'{width}min'),'label':labels})
                for (b,l),v in temp.groupby(['block','label']).size().items(): blocks[p.name,width,str(b),l]+=int(v)
            # Canonical numeric predictor hashes: candidate duplicates only, not verified equality.
            keep=~repeated & ~labels.str.startswith('UNMAPPED:')
            h=pd.util.hash_pandas_object(numeric.replace([np.inf,-np.inf],np.nan),index=False)
            hashes.append(pd.DataFrame({'hash':h[keep].to_numpy(),'label':labels[keep].to_numpy(),'block':timestamp[keep].dt.floor('5min').astype(str).to_numpy(),'file':p.name}))
        m.update(rows=n,columns=len(schema),column_names='; '.join(schema)); print(p.name,n,'rows')
    pd.DataFrame(manifest).to_csv(OUT/'manifest.csv',index=False)
    def save(counter,cols,name):
        df=pd.DataFrame([(*k,v) for k,v in counter.items()],columns=cols+['count']); df.to_csv(OUT/name,index=False); return df
    c=save(counts,['file','class'],'class_counts.csv'); save(raw_labels,['file','raw_label'],'raw_labels.csv'); save(quality,['file','check'],'quality.csv'); save(feature_quality,['file','feature','check'],'feature_quality.csv')
    b=save(blocks,['file','minutes','block','class'],'temporal_blocks.csv')
    group_counts=b.groupby(['minutes','class']).size().rename('occupied_file_time_blocks').reset_index(); group_counts.to_csv(OUT/'temporal_group_counts.csv',index=False)
    # Hash-based duplicate candidates across harmonized predictors.
    h=pd.concat(hashes,ignore_index=True); dup=h[h.duplicated('hash',keep=False)]
    conflict=dup.groupby('hash').label.nunique(); cross=dup[['hash','file','block']].drop_duplicates().groupby('hash').size() if len(dup) else pd.Series(dtype=int)
    summary={'predictor_hash_duplicate_excess_rows':int(h.duplicated('hash').sum()),'conflicting_label_hash_groups':int((conflict>1).sum()),'hash_groups_spanning_multiple_file_time_blocks':int((cross>1).sum()),'note':'Hash matches are candidates; verify equality before exclusions. Occupied blocks are not independent connected groups. No split has been validated.'}
    total=c.groupby('class')['count'].sum().sort_values(ascending=False); valid=total[total.index.isin(LABELS.values())]
    if len(valid):
        summary['observed_target_class_imbalance_ratio']=float(valid.max()/valid.min()) if len(valid)==4 else None
        (valid/valid.sum()).rename('prevalence').to_csv(OUT/'class_prevalence.csv')
        ax=valid.plot.bar(logy=True,color='steelblue'); ax.set_ylabel('Number of flows (log scale)'); ax.set_xlabel('Class'); ax.set_title('Observed target class distribution (before cleaning)'); plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(OUT/'class_distribution.png',dpi=300); plt.close()
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)); print(c.to_string(index=False)); print(group_counts.to_string(index=False)); print(summary)
    shutil.make_archive('audit_results','zip',OUT)

if __name__=='__main__': audit()
