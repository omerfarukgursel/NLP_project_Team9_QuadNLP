"""Pair-only error analysis on VALIDATION predictions (seeds 1-3). Does not touch the test set.
Run: python eval/02_error_analysis_dev.py [--pairs pairs.csv] [--preds preds/]"""
import argparse, os
import numpy as np, pandas as pd
WORK = os.environ.get("WORK_DIR", "/kaggle/working")
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default=f"{WORK}/pairs.csv"); ap.add_argument("--preds", default=f"{WORK}/preds")
a = ap.parse_args()
va = pd.read_csv(a.pairs, keep_default_na=False, usecols=["level", "split", "doc", "pos", "pair_a", "pair_b"])
va = va[(va.level == "hard") & (va.split == "validation")]
va = va.assign(n_pairs=va.groupby("doc")["pos"].transform("size"))
nw = lambda s: len(str(s).split())
rows = []
for s in [1, 2, 3]:
    p = pd.read_csv(f"{a.preds}/val_hard_pair_s{s}.csv")
    m = p.merge(va[["doc", "pos", "pair_a", "pair_b", "n_pairs"]], on=["doc", "pos"])
    m["seed"] = s; rows.append(m)
d = pd.concat(rows)
err = d[d.pred != d.label].copy()
print("errors per seed:", err.groupby("seed").size().to_dict(), "| pairs per seed:", len(d) // 3)
lab = d.set_index(["seed", "doc", "pos"]).label
err["short"] = (err.pair_a.map(nw) <= 5) | (err.pair_b.map(nw) <= 5)
err["near_change"] = [any(lab.get((r.seed, r.doc, r.pos + k), 0) == 1 for k in (-1, 1)) for r in err.itertuples()]
err["edge"] = (err.pos <= 1) | (err.pos >= err.n_pairs - 2)
err["type"] = np.where(err.label == 1, "FN: missed change", "FP: false alarm")
e1 = err[err.seed == 1]
print("\n== seed 1 error categories ==")
for name, g in [("type", e1.type), ("authors", e1.n_authors.astype(str) + " authors"),
                ("short sentence (<=5 words)", np.where(e1.short, "short", "long")),
                ("next to another change", np.where(e1.near_change, "neighbour change", "isolated")),
                ("document edge (first/last 2 pairs)", np.where(e1.edge, "edge", "middle"))]:
    print(f"\n{name}:\n", pd.Series(g).value_counts().to_string())
key = err.groupby(["doc", "pos"]).seed.nunique()
print("\nwrong in all 3 seeds:", int((key == 3).sum()), "| in at least one:", len(key))
