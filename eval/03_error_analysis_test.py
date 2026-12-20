"""Test-set error analysis: pair-only vs context (3 seeds each), written after all choices were fixed.
Reads preds/test_hard_{pair,context}_s{1,2,3}.csv and pairs.csv (for the sentence text).
Writes results/test_error_categories.csv and prints precision/recall, error categories, agreement, examples.
Run: python eval/03_error_analysis_test.py [--pairs pairs.csv] [--preds preds/] [--out results/]"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support as prf
WORK = os.environ.get("WORK_DIR", "/kaggle/working")
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default=f"{WORK}/pairs.csv"); ap.add_argument("--preds", default=f"{WORK}/preds")
ap.add_argument("--out", default=WORK)
a = ap.parse_args()
te = pd.read_csv(a.pairs, keep_default_na=False,
                 usecols=["level", "split", "doc", "pos", "n_authors", "label", "pair_a", "pair_b"])
te = te[(te.level == "hard") & (te.split == "test")].reset_index(drop=True)
te["n_pairs"] = te.groupby("doc")["pos"].transform("size")
print("test pairs", len(te), "| documents", te.doc.nunique(), "| change rate", round(te.label.mean(), 3))
P = {m: [pd.read_csv(f"{a.preds}/test_hard_{m}_s{s}.csv") for s in (1, 2, 3)] for m in ("pair", "context")}
for m in P:
    for s, p in enumerate(P[m], 1):
        assert (p.doc.values == te.doc.values).all() and (p.pos.values == te.pos.values).all()
        pr, rc, f, _ = prf(p.label, p.pred, labels=[1], average=None)
        print(m, s, "macroF1", round(f1_score(p.label, p.pred, average="macro"), 4), "P", round(pr[0], 3), "R", round(rc[0], 3),
              "errors", int((p.pred != p.label).sum()), "FN", int(((p.pred == 0) & (p.label == 1)).sum()),
              "FP", int(((p.pred == 1) & (p.label == 0)).sum()), "predicted-change share", round(p.pred.mean(), 3))
nw = lambda s: len(str(s).split())
te["short"] = (te.pair_a.map(nw) <= 5) | (te.pair_b.map(nw) <= 5)
lab = te.set_index(["doc", "pos"]).label
te["near"] = [any(lab.get((d, p + k), 0) == 1 for k in (-1, 1)) for d, p in zip(te.doc, te.pos)]
te["edge"] = (te.pos <= 1) | (te.pos >= te.n_pairs - 2)
for m in P:
    te[f"err_{m}"] = sum((p.pred.values != te.label.values).astype(int) for p in P[m])   # seeds that are wrong (0..3)
    te[f"pm_{m}"] = np.mean([p.prob1 for p in P[m]], axis=0)
rate = lambda mask, col: te.loc[mask, col].mean() / 3
cats = [("all", te.label >= 0), ("true change (misses)", te.label == 1), ("true no-change (false alarms)", te.label == 0),
        ("2 authors", te.n_authors == 2), ("3 authors", te.n_authors == 3), ("4 authors", te.n_authors == 4),
        ("next to another change", te.near), ("within 2 pairs of document edge", te.edge),
        ("sentence of <= 5 words", te.short)]
cat = pd.DataFrame([(n, int(m.sum()), round(rate(m, "err_pair") * 100, 1), round(rate(m, "err_context") * 100, 1)) for n, m in cats],
                   columns=["subset", "pairs", "pair_error_pct", "context_error_pct"])
print("\n", cat.to_string(index=False))
os.makedirs(a.out, exist_ok=True); cat.to_csv(f"{a.out}/test_error_categories.csv", index=False)
for na in (2, 3, 4):
    m = te.n_authors == na
    print("macro-F1, documents with", na, "authors:",
          {k: round(float(np.mean([f1_score(p.label[m], p.pred[m], average="macro") for p in P[k]])), 4) for k in P})
for k in P:
    e = np.stack([(p.pred.values != te.label.values) for p in P[k]])
    print(k, "wrong in all 3 seeds:", int(e.all(0).sum()), "| in at least one:", int(e.any(0).sum()))
ep, ec = te.err_pair >= 2, te.err_context >= 2          # majority vote over the 3 seeds is wrong
print("\nmajority-vote errors: pair", int(ep.sum()), "| context", int(ec.sum()), "| both", int((ep & ec).sum()),
      "| only pair", int((ep & ~ec).sum()), "| only context", int((~ep & ec).sum()))
print("only-context errors: misses", int(((te.label == 1) & ec & ~ep).sum()), "false alarms", int(((te.label == 0) & ec & ~ep).sum()))
print("only-pair errors:    misses", int(((te.label == 1) & ep & ~ec).sum()), "false alarms", int(((te.label == 0) & ep & ~ec).sum()))

def show(mask, title, n=4):
    print("\n###", title)
    for _, r in te[mask].sample(min(n, int(mask.sum())), random_state=1).iterrows():
        print(f"doc {r.doc} pos {r.pos} authors={r.n_authors} label={r.label} p_pair={r.pm_pair:.2f} p_ctx={r.pm_context:.2f}\n  A: {r.pair_a[:170]}\n  B: {r.pair_b[:170]}")
show((te.label == 1) & (te.pm_pair > .9) & (te.pm_context > .9), "both right (change)")
show((te.label == 1) & (te.pm_pair > .8) & (te.pm_context < .3), "pair-only right, context misses")
show((te.label == 0) & (te.pm_pair < .1) & (te.pm_context > .8), "context-only false alarm")
show((te.label == 1) & (te.pm_pair < .2) & (te.pm_context < .2), "both miss")
