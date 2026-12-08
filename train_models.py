"""Validation-only model selection. No test arrays opened."""
import argparse, itertools, json, time, gc, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
import joblib

def preprocess(X):
    prep=make_pipeline(SimpleImputer(strategy="median"),VarianceThreshold(),MinMaxScaler())
    return prep,prep.fit_transform(X).astype(np.float32,copy=False)

def metrics(cm):
    d=cm.diagonal(); actual=cm.sum(1); predicted=cm.sum(0)
    recall=np.divide(d,actual,out=np.zeros(4),where=actual!=0)
    f1=np.divide(2*d,actual+predicted,out=np.zeros(4),where=actual+predicted!=0)
    return dict(macro_f1=float(f1.mean()),accuracy=float(d.sum()/cm.sum()),
                benign_fpr=float(1-recall[0]),udp_recall=float(recall[3]))

def build(kind,params,seed,jobs,y,alpha=0):
    if kind=="XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(**params,objective="multi:softprob",num_class=4,
                             tree_method="hist",random_state=seed,n_jobs=jobs,verbosity=0)
    w=(len(y)/(4*np.bincount(y,minlength=4)))**alpha
    return RandomForestClassifier(**params,criterion="gini",random_state=seed,
                                  n_jobs=jobs,class_weight=dict(enumerate(w)))

def evaluate(model,prep,X,y):
    cm=np.zeros((4,4),dtype=np.int64)
    for i in range(0,len(y),50000):
        pred=model.predict(prep.transform(X[i:i+50000]).astype(np.float32,copy=False))
        cm+=confusion_matrix(y[i:i+50000],pred,labels=range(4))
    return metrics(cm),cm.tolist()

def choose(rows):
    # If no feasible candidate exists, retain least FPR with best macro F1 as
    # explicitly infeasible comparator, not a claim of meeting constraint.
    return min(rows,key=lambda r:(not r["feasible"],-r["macro_f1"] if r["feasible"] else r["benign_fpr"],-r["macro_f1"],r["id"]))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=Path("stage3_data"))
    ap.add_argument("--out",type=Path,default=Path("stage3_results"))
    ap.add_argument("--jobs",type=int,default=2)
    ap.add_argument("--family",choices=["RF","XGB","WRF","all"],default="all")
    a=ap.parse_args()
    import xgboost
    meta=json.loads((a.data/"export_summary.json").read_text())
    assert meta["complete"]
    a.out.mkdir(exist_ok=True)
    signature={"export_sha256":hashlib.sha256((a.data/"export_summary.json").read_bytes()).hexdigest(),
               "python":sys.version,"numpy":np.__version__,"sklearn":sklearn.__version__,
               "xgboost":xgboost.__version__,"jobs":a.jobs,"seed":42}
    env=a.out/"environment.json"
    if env.exists(): assert json.loads(env.read_text())==signature,"Run settings changed; use new output"
    else: env.write_text(json.dumps(signature,indent=2))
    X=np.load(a.data/"train_X.npy",mmap_mode="r"); y=np.load(a.data/"train_y.npy")
    V=np.load(a.data/"validation_X.npy",mmap_mode="r"); vy=np.load(a.data/"validation_y.npy")
    assert len(X)==len(y) and len(V)==len(vy)
    assert np.bincount(y,minlength=4).tolist()==meta["exported_counts"]["train"]
    assert np.bincount(vy,minlength=4).tolist()==meta["exported_counts"]["validation"]
    prep,T=preprocess(X)
    print("Training shape:",T.shape,"Validation:",V.shape,flush=True)
    joblib.dump(prep,a.out/"validation_preprocessing.joblib")
    def run(kind,params,alpha,idx):
        ident=f"{kind}_{idx:02d}"
        path=a.out/(ident+".json")
        if path.exists():
            r=json.loads(path.read_text()); assert r["params"]==params and r["alpha"]==alpha
            return r
        print("START",ident,params,"alpha",alpha,flush=True)
        t=time.perf_counter()
        m=build(kind,params,42,a.jobs,y,alpha)
        m.fit(T,y)
        fit=time.perf_counter()-t
        scores,cm=evaluate(m,prep,V,vy)
        r=dict(id=ident,kind=kind,params=params,alpha=alpha,fit_seconds=fit,
               feasible=scores["benign_fpr"]<=.001,confusion=cm,**scores)
        path.write_text(json.dumps(r,indent=2))
        print("DONE",ident,"F1",scores["macro_f1"],"FPR",scores["benign_fpr"],"seconds",round(fit),flush=True)
        del m; gc.collect()
        return r
    families={}
    for kind,grid in [("RF",dict(n_estimators=[40,120],max_depth=[15,None],max_features=[3,"sqrt"])),
                      ("XGB",dict(n_estimators=[300,1000],max_depth=[3,5],learning_rate=[.05,.2]))]:
        if a.family not in (kind,"all"): continue
        rows=[run(kind,dict(zip(grid,vals)),0,i) for i,vals in enumerate(itertools.product(*grid.values()))]
        families[kind]=choose(rows)
        (a.out/(kind+"_selected.json")).write_text(json.dumps(families[kind],indent=2))
    if a.family in ("WRF","all"):
        rf=json.loads((a.out/"RF_selected.json").read_text())
        rows=[rf]+[run("WRF",rf["params"],alpha,i) for i,alpha in enumerate([.25,.5,.75,1],1)]
        # alpha=0 is the baseline; improved model is best positive alpha, even if
        # inferior. Report unconstrained fallback and compare against alpha=0.
        families["WRF"]=choose(rows[1:])
        (a.out/"WRF_selected.json").write_text(json.dumps(families["WRF"],indent=2))
    rows=[json.loads(p.read_text()) for p in sorted(a.out.glob("*.json")) if p.stem.split("_")[-1].isdigit()]
    pd.DataFrame(rows).to_csv(a.out/"validation_results.csv",index=False)
    print(json.dumps(families,indent=2),flush=True)
if __name__=="__main__": main()
