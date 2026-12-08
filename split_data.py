"""Stage 2: representative temporal-block split, using Stage 1 SQLite read-only."""
import argparse
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

CLASSES = ["Benign", "LOIC-HTTP", "HOIC", "LOIC-UDP"]
PARTS = ["train", "validation", "test"]
TARGET = np.array([.6,.2,.2])

def allocate(counts, minimum):
    # Binary assignment variables, plus absolute relative deviations from target.
    n, k = counts.shape
    total = counts.sum(axis=0)
    if (total == 0).any() or ((counts>0).sum(axis=0)<3*minimum).any():
        return None, "Insufficient representative blocks for requested support"
    normalized = counts / total
    m = 3*n+3*k
    rows=[]; low=[]; high=[]
    def add(entries, lo, hi):
        rows.append(entries); low.append(lo); high.append(hi)
    for i in range(n):
        add({3*i+p:1 for p in range(3)},1,1)
    for p in range(3):
        for j in range(k):
            indices = {3*i+p:1 for i in range(n) if counts[i,j]>0}
            add(indices,minimum,np.inf)
            d = 3*n+p*k+j
            vals = {3*i+p:normalized[i,j] for i in range(n) if counts[i,j]}
            add({**vals,d:-1},-np.inf,TARGET[p])
            add({**vals,d:1},TARGET[p],np.inf)
    A=lil_matrix((len(rows),m))
    for i,r in enumerate(rows):
        for j,v in r.items(): A[i,j]=v
    obj=np.r_[np.zeros(3*n),np.ones(3*k)]
    result=milp(obj,integrality=np.r_[np.ones(3*n),np.zeros(3*k)],
                bounds=Bounds(np.zeros(m),np.ones(m)),
                constraints=LinearConstraint(A.tocsr(),low,high),
                options={"time_limit":90,"mip_rel_gap":0.001})
    if result.x is None:
        return None, str(result.message)
    x=result.x[:3*n].reshape(n,3)
    if not np.allclose(x,np.round(x),atol=1e-5) or not np.allclose(x.sum(axis=1),1):
        return None,"No integral assignment found"
    p=x.argmax(axis=1)
    if any(((counts[p==i]>0).sum(axis=0)<minimum).any() for i in range(3)):
        return None,"Assignment failed coverage verification"
    return p,str(result.message)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage1",type=Path,default=Path("stage1_results"))
    ap.add_argument("--out",type=Path,default=Path("stage2_results"))
    a=ap.parse_args()
    if a.out.exists():
        raise SystemExit("Output directory exists; choose a new --out")
    a.out.mkdir(parents=True)
    s=json.loads((a.stage1/"summary.json").read_text())
    if s["smoke_only"]: raise ValueError("Full Stage 1 required")
    blocks=pd.read_csv(a.stage1/"block_mapping.csv")
    # Stage 1 emitted blocks in insertion order, which is the SQLite block ID.
    blocks.insert(0,"block_id",np.arange(len(blocks)))
    assert len(blocks)==s["time_blocks"]
    db=(a.stage1/"groups.sqlite").resolve()
    if not db.is_file(): raise FileNotFoundError(db)
    counts=np.zeros((len(blocks),4),dtype=np.int64)
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        print("Counting unique representatives by original block...",flush=True)
        for b,mask,n in conn.execute("SELECT block,labels,COUNT(*) FROM patterns GROUP BY block,labels"):
            if mask in (1,2,4,8): counts[b,mask.bit_length()-1]=n
    for j,c in enumerate(CLASSES):
        assert counts[:,j].sum()==s["counts"]["unique_"+c],c
        blocks[c]=counts[:,j]
    expected=pd.read_csv(a.stage1/"connected_groups.csv").set_index("group")[CLASSES].sort_index()
    observed=blocks.groupby("group")[CLASSES].sum()
    observed=observed[observed.sum(axis=1)>0].sort_index()
    pd.testing.assert_frame_equal(observed,expected)
    blocks.to_csv(a.out/"representative_blocks.csv",index=False)
    active=counts.sum(axis=1)>0
    coverage=dict(zip(CLASSES,(counts>0).sum(axis=0).astype(int).tolist()))
    print("Representative block coverage:",coverage,flush=True)
    # Preserve original three-block minimum; no silent fallback.
    p,message=allocate(counts[active],3)
    summary={"protocol":"Global canonical float32 deduplication, first observed representative assigned by 2-minute block; original connected-group isolation relaxed",
             "representative_blocks_per_class":coverage,"solver":message,
             "minimum_blocks_per_class_per_partition":3,"target":[.6,.2,.2],
             "split_created":p is not None,
             "limitation":"No canonical vector occurs twice; temporal blocks are disjoint, but original connected groups and sessions may span partitions."}
    if p is not None:
        blocks["partition"]="empty"
        blocks.loc[active,"partition"]=[PARTS[i] for i in p]
        blocks.to_csv(a.out/"split_mapping.csv",index=False)
        stats=blocks.groupby("partition")[CLASSES].sum().reindex(PARTS)
        stats.to_csv(a.out/"split_counts.csv")
        support=blocks.groupby("partition")[CLASSES].agg(lambda x:int((x>0).sum())).reindex(PARTS)
        support.to_csv(a.out/"split_block_support.csv")
        assert (support>=3).all().all()
        assert (stats.sum()==counts.sum(axis=0)).all()
        summary["actual_total_fractions"]=(stats.sum(axis=1)/stats.to_numpy().sum()).to_dict()
        summary["original_groups_spanning_partitions"]=int((blocks[active].groupby("group").partition.nunique()>1).sum())
        print(stats.to_string(),flush=True)
    (a.out/"split_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__": main()
