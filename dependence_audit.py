"""Post-hoc exposure analysis of the frozen final test; no fitting or tuning."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = ["Benign", "LOIC-HTTP", "HOIC", "LOIC-UDP"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path, default=Path("final_evidence"))
    ap.add_argument("--out", type=Path, default=Path("dependence_results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.evidence / "stage2_results/split_mapping.csv")
    assert m.block_id.is_unique
    dev = set(m.loc[m.partition != "test", "group"])
    t = m[m.partition == "test"].copy()
    t["exposed"] = t.group.isin(dev)
    counts = t.groupby("exposed")[CLASSES].sum()
    counts.to_csv(a.out / "exposure_counts.csv")
    rows = []
    for model in ("RF", "WRF", "XGB"):
        for seed in range(42, 47):
            with np.load(a.evidence / f"stage4_results/{model}_{seed}.npz") as z:
                assert set(z["groups"]) == set(t.block_id)
                for exposed in (False, True):
                    ids = t.loc[t.exposed == exposed, "block_id"]
                    cm = z["mats"][np.isin(z["groups"], ids)].sum(axis=0)
                    assert np.array_equal(cm.sum(1), counts.loc[exposed])
                    n = cm.sum(1)
                    rows.append(dict(model=model, seed=seed, exposed=exposed,
                        rows=int(n.sum()), udp_support=int(n[3]),
                        udp_correct=int(cm[3,3]), udp_recall=cm[3,3]/n[3],
                        benign_fpr=1-cm[0,0]/n[0], accuracy=cm.trace()/n.sum()))
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "exposure_metrics.csv", index=False)
    print(counts)
    print(df.groupby(["model","exposed"])[["udp_recall","accuracy","benign_fpr"]].mean())
if __name__ == "__main__":
    main()
