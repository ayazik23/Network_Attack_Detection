"""Export fixed experiment arrays from Stage 1 and frozen Stage 2, bounded RAM."""
import argparse, json, sqlite3, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

CLASSES = ["Benign","LOIC-HTTP","HOIC","LOIC-UDP"]
PARTS = ["train","validation","test"]
MASKS = {1:0,2:1,4:2,8:3}

def quotas(counts, cap):
    counts=np.asarray(counts,dtype=np.int64)
    if counts.sum()<=cap: return counts.copy()
    if cap<=counts[3]+3: raise ValueError("Cap too small for all UDP and other classes")
    q=np.zeros(4,dtype=np.int64)
    q[3]=counts[3]
    exact=counts[:3]*(cap-q[3])/counts[:3].sum()
    q[:3]=np.floor(exact).astype(int)
    for j in np.argsort(-(exact-q[:3]))[:cap-q.sum()]: q[j]+=1
    assert (q>0).all() and (q<=counts).all() and q.sum()==cap
    return q

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage1",type=Path,default=Path("stage1_results"))
    p.add_argument("--stage2",type=Path,default=Path("stage2_results"))
    p.add_argument("--out",type=Path,default=Path("stage3_data"))
    p.add_argument("--train-cap",type=int,default=300000)
    a=p.parse_args()
    s=json.loads((a.stage2/"split_summary.json").read_text())
    if not s["split_created"]: raise ValueError("No frozen split")
    mapping_path=a.stage2/"split_mapping.csv"
    mapping=pd.read_csv(mapping_path)
    assert mapping.block_id.is_unique
    lookup=dict(zip(mapping.block_id,mapping.partition))
    counts=pd.read_csv(a.stage2/"split_counts.csv",index_col=0).loc[PARTS,CLASSES].to_numpy(dtype=np.int64)
    f=json.loads((a.stage1/"summary.json").read_text())["features"]
    targets=counts.copy()
    targets[0]=quotas(counts[0],a.train_cap)
    # Refit sample from the pooled development set, independent of test;
    # reuse exported train sample and select validation rows later by class.
    a.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(42)
    remaining=counts.copy(); need=targets.copy()
    observed=np.zeros_like(counts)
    written=np.zeros(3,dtype=np.int64)
    arrays={}
    for i,name in enumerate(PARTS):
        n=int(targets[i].sum())
        arrays[i]=(open_memmap(a.out/(name+"_X.npy"),mode="w+",dtype=np.float32,shape=(n,f)),
                   open_memmap(a.out/(name+"_y.npy"),mode="w+",dtype=np.uint8,shape=(n,)),
                   open_memmap(a.out/(name+"_block.npy"),mode="w+",dtype=np.int32,shape=(n,)))
    db=(a.stage1/"groups.sqlite").resolve()
    if not db.is_file(): raise FileNotFoundError(db)
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as con:
        cur=con.execute("SELECT x,block,labels FROM patterns ORDER BY h")
        seen=0
        while True:
            rows=cur.fetchmany(10000)
            if not rows: break
            for x,b,mask in rows:
                if mask not in MASKS: continue
                i=PARTS.index(lookup[b]); j=MASKS[mask]
                observed[i,j]+=1
                r=int(remaining[i,j]); k=int(need[i,j])
                if r<=0: raise ValueError("Unexpected count")
                remaining[i,j]-=1
                if k==0 or (k<r and rng.integers(r)>=k): continue
                need[i,j]-=1
                pos=int(written[i]); X,y,g=arrays[i]
                v=np.frombuffer(x,dtype="<f4")
                if len(v)!=f: raise ValueError("Feature width mismatch")
                X[pos]=v; y[pos]=j; g[pos]=b
                written[i]+=1
            seen+=len(rows)
            if seen%250000==0: print(f"Scanned {seen:,} patterns",flush=True)
    assert np.array_equal(observed,counts) and not need.any() and not remaining.any()
    for i,(X,y,g) in arrays.items():
        for arr in (X,y,g): arr.flush()
        assert np.array_equal(np.bincount(y,minlength=4),targets[i])
        assert all(lookup[int(b)]==PARTS[i] for b in np.unique(g))
    summary={"complete":True,"classes":CLASSES,"features":f,"seed":42,
             "python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,
             "split_sha256":hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
             "full_counts":dict(zip(PARTS,counts.tolist())),
             "exported_counts":dict(zip(PARTS,targets.tolist())),
             "sampling":"Uniform without replacement within training classes, proportional among non-UDP classes, all training UDP retained; validation/test full; no feature preprocessing fitted yet."}
    (a.out/"export_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__": main()
