"""Recompute the test macro-F1, seed spread and paired bootstrap (hard level) from the saved predictions,
without a GPU. Reproduces results/test_results_hard.json. Also gives the pair-only intervals of easy and medium.
Run: python eval/05_bootstrap_from_preds.py [--preds results/preds]"""
import argparse, os, json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
ap = argparse.ArgumentParser(); ap.add_argument("--preds", default=os.environ.get("WORK_DIR", "/kaggle/working") + "/preds")
A = ap.parse_args()

def macro_from(cnt):                      # cnt [..., 4] = tp, fp, fn, tn per resample
    tp, fp, fn, tn = [cnt[..., i] for i in range(4)]
    return (2*tp/(2*tp+fp+fn+1e-12) + 2*tn/(2*tn+fn+fp+1e-12)) / 2

def load(level, mode, seeds=(1, 2, 3)):
    ps = [pd.read_csv(f"{A.preds}/test_{level}_{mode}_s{s}.csv") for s in seeds]
    y, docs = ps[0].label.values, ps[0].doc.values
    ud, inv = np.unique(docs, return_inverse=True)
    f1s, cs = [], []
    for p in ps:
        pred = p.pred.values
        c = np.zeros((len(ud), 4))
        for k, m in enumerate([(pred == 1) & (y == 1), (pred == 1) & (y == 0), (pred == 0) & (y == 1), (pred == 0) & (y == 0)]):
            c[:, k] = np.bincount(inv, weights=m.astype(float), minlength=len(ud))
        f1s.append(f1_score(y, pred, average="macro")); cs.append(c)
    return f1s, cs, len(ud)

def weights(D, B=1000):
    rng = np.random.default_rng(0)
    return np.stack([np.bincount(rng.integers(0, D, D), minlength=D) for _ in range(B)])

res = {}
boots = {}
for level, modes in [("hard", ["pair", "context"]), ("easy", ["pair"]), ("medium", ["pair"])]:
    for m in modes:
        f1s, cs, D = load(level, m)
        W = weights(D)
        b = np.mean([macro_from(W @ c) for c in cs], axis=0); boots[(level, m)] = b
        lo, hi = np.percentile(b, [2.5, 97.5])
        res[f"{level}_{m}"] = dict(seeds=[round(float(x), 4) for x in f1s], mean=round(float(np.mean(f1s)), 4),
                                   std=round(float(np.std(f1s, ddof=1)), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])
g = np.mean(load("hard", "context")[0]) - np.mean(load("hard", "pair")[0])
gb = boots[("hard", "context")] - boots[("hard", "pair")]
glo, ghi = np.percentile(gb, [2.5, 97.5])
res["hard_gain_context_minus_pair"] = dict(mean=round(float(g), 4), ci95=[round(float(glo), 4), round(float(ghi), 4)],
                                           real=bool(g >= 0.01 and glo > 0))
print(json.dumps(res, indent=1))
