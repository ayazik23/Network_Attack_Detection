"""Optional exploratory validation-only sensitivity analysis; frozen final test untouched."""
import argparse, json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from train_models import preprocess, build, evaluate
from export_data import PARTS, CLASSES, MASKS

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage1", type=Path, default=Path("stage1_results"))
    p.add_argument("--stage2", type=Path, default=Path("stage2_results"))
    p.add_argument("--data", type=Path, default=Path("stage3_data"))
    p.add_argument("--selection", type=Path, default=Path("stage3_results"))
    p.add_argument("--out", type=Path, default=Path("random_split_diagnostic"))
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    meta = json.loads((a.data / "export_summary.json").read_text())
    m = pd.read_csv(a.stage2 / "split_mapping.csv")
    dev = set(m.loc[m.partition != "test", "block_id"])
    config = json.loads((a.selection / "RF_selected.json").read_text())
    train = np.array(meta["exported_counts"]["train"], dtype=np.int64)
    val = np.array(meta["exported_counts"]["validation"], dtype=np.int64)
    total = np.array(meta["full_counts"]["train"]) + np.array(meta["full_counts"]["validation"])
    # Disjoint random samples without replacement from unique development rows.
    need = np.stack([train, val, total - train - val])
    assert (need >= 0).all()
    initial = need.copy()
    a.out.mkdir(parents=True, exist_ok=False)
    F = meta["features"]
    arrays = [(open_memmap(a.out / f"{name}_X.npy", mode="w+", dtype="float32",
                           shape=(int(q.sum()), F)),
               open_memmap(a.out / f"{name}_y.npy", mode="w+", dtype="uint8",
                           shape=(int(q.sum()),))) for name,q in zip(("train","validation"),initial)]
    written = [0,0]
    rng = np.random.default_rng(42)
    database = (a.stage1 / "groups.sqlite").resolve()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as con:
        for x,b,mask in con.execute("SELECT x,block,labels FROM patterns ORDER BY h"):
            if b not in dev or mask not in MASKS:
                continue
            c = MASKS[mask]
            n = int(need[:,c].sum())
            assert n > 0
            k = int(np.searchsorted(np.cumsum(need[:,c]), rng.integers(n), side="right"))
            need[k,c] -= 1
            if k < 2:
                X,y = arrays[k]
                X[written[k]] = np.frombuffer(x, dtype="<f4")
                y[written[k]] = c
                written[k] += 1
    assert not need.any()
    for k,(X,y) in enumerate(arrays):
        X.flush(); y.flush()
        assert np.array_equal(np.bincount(y,minlength=4), initial[k])
    X,y = arrays[0]; V,vy = arrays[1]
    prep,T = preprocess(X)
    model = build("RF",config["params"],42,a.jobs,y,0)
    model.fit(T,y)
    scores,cm = evaluate(model,prep,V,vy)
    result = {"status":"executed exploratory validation diagnostic",
              "protocol":"random unique development rows; final test excluded; same class quotas",
              "block_validation":{k:config[k] for k in scores},
              "random_validation":scores,"confusion":cm,
              "difference":{k:scores[k]-config[k] for k in scores},
              "limitation":"No exact duplicate leakage; changed group assignment and composition. Not causal, not an independent final test. RF parameters were selected on the original block validation."}
    (a.out / "comparison.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__ == "__main__":
    main()
