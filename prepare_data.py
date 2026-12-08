"""Stage 1: disk-backed canonical predictor and temporal-group feasibility audit."""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"benign": 0, "ddos attacks-loic-http": 1,
          "ddos attack-hoic": 2, "ddos attack-loic-udp": 3}
NAMES = ["Benign", "LOIC-HTTP", "HOIC", "LOIC-UDP"]
EXCLUDE = {"label", "timestamp", "flow id", "src ip", "dst ip", "source ip",
           "destination ip", "src port", "dst port", "source port",
           "destination port", "protocol", "destination port", "source port",
           "sport", "dport", "source address", "destination address"}

def schema(path):
    cols = pd.read_csv(path, nrows=0).columns
    mapping = {c.strip().lower(): c for c in cols}
    if len(mapping) != len(cols):
        raise ValueError(f"Duplicate normalized names: {path}")
    return mapping

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("cic_data"))
    ap.add_argument("--out", type=Path, default=Path("stage1_results"))
    ap.add_argument("--chunksize", type=int, default=25000)
    ap.add_argument("--minutes", type=int, default=2)
    ap.add_argument("--smoke", type=int, default=0, help="Maximum rows per file; diagnostic only")
    a = ap.parse_args()
    if min(a.chunksize, a.minutes) < 1 or a.smoke < 0:
        ap.error("Invalid arguments")
    paths = []
    for date in ("20-02-2018", "21-02-2018"):
        hits = sorted(a.data.rglob(f"*{date}*TrafficForML*.csv"))
        if len(hits) != 1:
            raise SystemExit(f"Expected one CSV for {date} in {a.data}, found {hits}")
        paths.append(hits[0])
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    db = out / "groups.sqlite"
    if db.exists():
        raise SystemExit(f"{db} already exists. Use a new --out directory; no data overwritten.")
    maps = [schema(p) for p in paths]
    features = sorted(set(maps[0]) & set(maps[1]) - EXCLUDE)
    if not features or not all({"timestamp", "label"} <= set(m) for m in maps):
        raise ValueError("Missing required schema")
    print(f"Common predictors: {len(features)}", flush=True)
    (out / "features.json").write_text(json.dumps(features, indent=2))
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA cache_size=-65536")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("CREATE TABLE patterns (h BLOB PRIMARY KEY, x BLOB NOT NULL, block INTEGER, labels INTEGER, n INTEGER) WITHOUT ROWID")
    parent = []
    blocks = {}
    def get_block(key):
        if key not in blocks:
            blocks[key] = len(parent)
            parent.append(len(parent))
        return blocks[key]
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        i, j = root(i), root(j)
        if i != j:
            parent[max(i,j)] = min(i,j)
    counts = Counter()
    manifests = []
    for file_index, (path, mapping) in enumerate(zip(paths, maps)):
        print(f"Reading {path}", flush=True)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for b in iter(lambda: f.read(1024*1024), b""):
                digest.update(b)
        manifests.append({"file":path.name, "size":path.stat().st_size, "sha256":digest.hexdigest()})
        seen = 0
        keys = features + ["timestamp", "label"]
        for frame in pd.read_csv(path, usecols=[mapping[k] for k in keys],
                                 dtype=str, chunksize=a.chunksize, nrows=a.smoke or None):
            frame.columns = frame.columns.str.strip().str.lower()
            seen += len(frame)
            labels = frame["label"].str.strip().str.lower().map(LABELS)
            ts = pd.to_datetime(frame["timestamp"], format="mixed", dayfirst=True, errors="coerce")
            valid = labels.notna() & ts.notna()
            counts["raw_rows"] += len(frame)
            counts["excluded_label_or_timestamp"] += int((~valid).sum())
            for c,v in labels.value_counts().items():
                counts["raw_"+NAMES[int(c)]] += int(v)
            if not valid.any():
                continue
            # Reject date mismatches rather than silently merging different capture days.
            if not ts[valid].dt.day.eq(20+file_index).all() or not ts[valid].dt.month.eq(2).all() or not ts[valid].dt.year.eq(2018).all():
                raise ValueError(f"Unexpected parsed date in {path}")
            x = frame.loc[valid, features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="<f4")
            x[~np.isfinite(x)] = np.nan
            x[x == 0] = 0.0  # signed zeros are equivalent
            x[np.isnan(x)] = np.float32(np.nan)  # canonical missing value
            times = ts[valid].dt.floor(f"{a.minutes}min")
            groups = [get_block((file_index, str(t))) for t in times]
            labs = labels[valid].astype(int).to_numpy()
            # Aggregate identical patterns within the chunk before disk lookup.
            pending = {}
            for row, group, label in zip(x, groups, labs):
                label = int(label)
                blob = row.tobytes()
                h = hashlib.blake2b(blob, digest_size=16).digest()
                if h in pending:
                    old, g, mask, n = pending[h]
                    if old != blob:
                        raise RuntimeError("Hash collision")
                    union(g, group)
                    pending[h] = (old, g, mask | (1 << label), n+1)
                else:
                    pending[h] = (blob, group, 1 << label, 1)
            with conn:
                for h, (blob, group, mask, n) in pending.items():
                    hit = conn.execute("SELECT x,block,labels,n FROM patterns WHERE h=?", (h,)).fetchone()
                    if hit is None:
                        conn.execute("INSERT INTO patterns VALUES (?,?,?,?,?)", (h,blob,group,mask,n))
                    else:
                        old, g, oldmask, oldn = hit
                        if old != blob:
                            raise RuntimeError("Hash collision")
                        union(g, group)
                        conn.execute("UPDATE patterns SET labels=?,n=? WHERE h=?", (mask|oldmask, n+oldn,h))
            print(f"{path.name}: {seen:,} rows", flush=True)
    stats = defaultdict(Counter)
    for group, mask, n in conn.execute("SELECT block,labels,n FROM patterns"):
        counts["valid_rows"] += n
        if mask.bit_count() != 1:
            counts["conflicting_rows_excluded"] += n
            continue
        c = mask.bit_length()-1
        stats[root(group)][NAMES[c]] += 1
        counts["duplicate_excess_rows"] += n-1
        counts["unique_"+NAMES[c]] += 1
    rows = [{"group":g, **{k:v.get(k,0) for k in NAMES}} for g,v in sorted(stats.items())]
    pd.DataFrame(rows, columns=["group"]+NAMES).to_csv(out/"connected_groups.csv",index=False)
    pd.DataFrame([{"file_index":k[0],"time_block":k[1],"group":root(i)} for k,i in blocks.items()]).to_csv(out/"block_mapping.csv",index=False)
    coverage = {c:sum(r[c]>0 for r in rows) for c in NAMES}
    result = {"smoke_only":bool(a.smoke), "minutes":a.minutes,"features":len(features),
              "counts":dict(counts),"time_blocks":len(blocks),"connected_groups":len(rows),
              "groups_per_class":coverage,
              "necessary_coverage_condition":all(v>=9 for v in coverage.values()),
              "note":"At least nine groups per class is necessary, not sufficient, for three groups per class in each partition. No split or model has been fitted.",
              "manifest":manifests}
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    conn.close()
    print(json.dumps(result,indent=2),flush=True)

if __name__ == "__main__":
    main()
