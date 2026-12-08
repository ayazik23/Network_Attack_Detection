"""Frozen refit and test, five seeds, paired temporal-block bootstrap."""
import argparse,json,hashlib,time,gc
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score
from train_models import preprocess,build,metrics,choose
from export_data import quotas

CLASSES=["Benign","LOIC-HTTP","HOIC","LOIC-UDP"]
SEEDS=list(range(42,47))

def sample_dev(data,meta):
    # Stratified pooled development sample: allocate by ORIGINAL source counts,
    # then sample existing uniform training subset and full validation uniformly.
    rng=np.random.default_rng(42)
    full=np.array([meta["full_counts"][p] for p in ("train","validation")])
    q=quotas(full.sum(0),300000)
    nt=np.rint(q*full[0]/full.sum(0)).astype(int)
    nv=q-nt
    xs=[]; ys=[]
    for i,p in enumerate(("train","validation")):
        X=np.load(data/(p+"_X.npy"),mmap_mode="r")
        y=np.load(data/(p+"_y.npy"))
        idx=np.concatenate([rng.choice(np.flatnonzero(y==j),int(n),replace=False)
                            for j,n in enumerate((nt,nv)[i])])
        xs.append(X[idx]); ys.append(y[idx])
    return np.concatenate(xs),np.concatenate(ys),[nt.tolist(),nv.tolist()]

def details(cm):
    out=metrics(cm)
    d=cm.diagonal(); a=cm.sum(1); p=cm.sum(0)
    rec=np.divide(d,a,out=np.zeros(4),where=a!=0)
    prec=np.divide(d,p,out=np.zeros(4),where=p!=0)
    f1=np.divide(2*d,a+p,out=np.zeros(4),where=a+p!=0)
    out["balanced_accuracy"]=float(rec.mean())
    for j,c in enumerate(CLASSES):
        for name,v in [("precision",prec),("recall",rec),("f1",f1),("support",a)]:
            out[c+"_"+name]=float(v[j])
    return out

def evaluate_test(model,prep,X,y,g):
    groups,gi=np.unique(g,return_inverse=True)
    mats=np.zeros((len(groups),4,4),dtype=np.int64)
    prob=np.empty((len(y),4),dtype=np.float32)
    start=time.perf_counter()
    for i in range(0,len(y),50000):
        sl=slice(i,i+50000)
        z=prep.transform(X[sl]).astype(np.float32,copy=False)
        pr=model.predict_proba(z)
        prob[sl]=pr
        pred=pr.argmax(1)
        ix=gi[sl]*16+y[sl].astype(np.int64)*4+pred
        mats+=np.bincount(ix,minlength=len(groups)*16).reshape(-1,4,4)
    elapsed=time.perf_counter()-start
    cm=mats.sum(0); r=details(cm)
    for j,c in enumerate(CLASSES):
        r[c+"_AP"]=float(average_precision_score(y==j,prob[:,j]))
    r["macro_AP"]=float(np.mean([r[c+"_AP"] for c in CLASSES]))
    r["predict_seconds"]=elapsed
    return r,mats,groups

def bootstrap(base,weighted):
    rng=np.random.default_rng(42); vals=[]
    n=base.shape[1]
    for _ in range(2000):
        idx=rng.integers(n,size=n)
        a=base[:,idx].sum(1); b=weighted[:,idx].sum(1)
        # omit replicates lacking any true class; same sampled blocks all seeds
        if (a.sum(2)==0).any(): continue
        vals.append([np.mean([metrics(bb)[k]-metrics(aa)[k] for aa,bb in zip(a,b)])
                     for k in ("macro_f1","udp_recall","benign_fpr")])
    return {"valid_replicates":len(vals),"requested":2000,
            "intervals":dict(zip(("macro_f1","udp_recall","benign_fpr"),
                                 np.quantile(vals,[.025,.975],axis=0).T.tolist())) if vals else {}}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("stage3_data"))
    p.add_argument("--selection",type=Path,default=Path("stage3_results"))
    p.add_argument("--out",type=Path,default=Path("stage4_results"))
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    meta=json.loads((a.data/"export_summary.json").read_text())
    env=json.loads((a.selection/"environment.json").read_text())
    assert env["export_sha256"]==hashlib.sha256((a.data/"export_summary.json").read_bytes()).hexdigest()
    configs={k:json.loads((a.selection/(k+"_selected.json")).read_text()) for k in ("RF","XGB","WRF")}
    assert configs["RF"]["params"]==configs["WRF"]["params"]
    fixed=json.loads((a.selection/"WRF_04.json").read_text())
    assert fixed["alpha"]==1
    if configs["WRF"]["alpha"]!=1: configs["FixedWRF"]=fixed
    a.out.mkdir(exist_ok=True)
    protocol={"configs":configs,"seeds":SEEDS,"cap":300000,"jobs":a.jobs,"export":env["export_sha256"],
              "bootstrap":"paired representative two-minute blocks; conditional descriptive interval, not independent sessions"}
    f=a.out/"frozen_protocol.json"
    if f.exists(): assert json.loads(f.read_text())==protocol
    else: f.write_text(json.dumps(protocol,indent=2))
    X,y,allocation=sample_dev(a.data,meta)
    prep,T=preprocess(X); del X
    joblib.dump(prep,a.out/"final_preprocessing.joblib")
    (a.out/"refit_summary.json").write_text(json.dumps({"source_counts":allocation,"class_counts":np.bincount(y,minlength=4).tolist(),"features":T.shape[1]},indent=2))
    V=np.load(a.data/"test_X.npy",mmap_mode="r"); vy=np.load(a.data/"test_y.npy"); g=np.load(a.data/"test_block.npy")
    assert np.bincount(vy,minlength=4).tolist()==meta["exported_counts"]["test"]
    allrows=[]; blocks={}
    for name,c in configs.items():
        blocks[name]=[]
        for seed in SEEDS:
            stem=a.out/f"{name}_{seed}"
            jf=stem.with_suffix(".json"); nf=stem.with_suffix(".npz")
            if jf.exists() and nf.exists():
                row=json.loads(jf.read_text()); mats=np.load(nf)["mats"]
            else:
                print("START",name,seed,flush=True)
                model=build(c["kind"],c["params"],seed,a.jobs,y,c["alpha"])
                t=time.perf_counter(); model.fit(T,y); elapsed=time.perf_counter()-t
                row,mats,groups=evaluate_test(model,prep,V,vy,g)
                row.update(model=name,seed=seed,alpha=c["alpha"],fit_seconds=elapsed)
                if seed==42: joblib.dump(model,stem.with_suffix(".joblib"))
                np.savez_compressed(nf,mats=mats,groups=groups)
                jf.write_text(json.dumps(row,indent=2))
                del model; gc.collect()
                print("DONE",name,seed,"F1",row["macro_f1"],"FPR",row["benign_fpr"],flush=True)
            allrows.append(row); blocks[name].append(mats)
    df=pd.DataFrame(allrows); df.to_csv(a.out/"test_runs.csv",index=False)
    keys=["macro_f1","balanced_accuracy","accuracy","benign_fpr","udp_recall","macro_AP","fit_seconds","predict_seconds"]
    df.groupby("model")[keys].agg(["mean","std"]).to_csv(a.out/"test_summary.csv")
    for name,ms in blocks.items():
        pd.DataFrame(ms[0].sum(0),index=CLASSES,columns=CLASSES).to_csv(a.out/(name+"_confusion_seed42.csv"))
    ci=bootstrap(np.array(blocks["RF"]),np.array(blocks["WRF"]))
    mean=df.groupby("model")[keys].mean()
    delta=(mean.loc["WRF"]-mean.loc["RF"]).to_dict()
    ci["mean_differences"]=delta
    ci["hypothesis_supported"]=bool(delta["macro_f1"]>=.01 and delta["udp_recall"]>=.05 and mean.loc["WRF","benign_fpr"]<=.001 and all(ci["intervals"].get(k,[-1])[0]>0 for k in ("macro_f1","udp_recall")))
    (a.out/"paired_bootstrap.json").write_text(json.dumps(ci,indent=2))
    print(mean.to_string(),flush=True); print(json.dumps(ci,indent=2),flush=True)
if __name__=="__main__": main()
