"""Print the validation tables of the report from results.csv (mean +- sample std per system, per-epoch means,
gaps to pair-only). The collapsed context5 seed 3 is excluded and replaced by its repeat (context5_rerun).
Run: python eval/06_summary_tables.py [--results results/results.csv]"""
import argparse, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--results", default=os.environ.get("WORK_DIR", "/kaggle/working") + "/results.csv")
A = ap.parse_args()
r = pd.read_csv(A.results); h = r[r.level == "hard"]
c5 = pd.concat([h[(h["mode"] == "context5") & (h.seed < 3)], h[h["mode"] == "context5_rerun"]])
groups = {"pair (3 ep)": h[h["mode"] == "pair"], "context k=1 (3 ep)": h[h["mode"] == "context"],
          "left-only (3 ep)": h[h["mode"] == "left3"], "right-only (3 ep)": h[h["mode"] == "right3"],
          "context k=2 (3 ep)": h[h["mode"] == "ctx2_3"], "pair (5 ep)": h[h["mode"] == "pair5"],
          "context k=1 (5 ep)": c5}
base = {3: groups["pair (3 ep)"].val_macro_f1.mean(), 5: groups["pair (5 ep)"].val_macro_f1.mean()}
print(f"{'system':22s} seeds  dev macro-F1        gap to pair-only (points)")
for n, g in groups.items():
    v = g.val_macro_f1.values; ep = int(g.epochs.iloc[0])
    sd = f"{v.std(ddof=1):.4f}" if len(v) > 1 else "  n/a "
    print(f"{n:22s} {len(v):>3d}   {v.mean():.4f} +- {sd}   {(v.mean() - base[ep]) * 100:+.2f}")
print("\nper-epoch mean dev macro-F1:")
for n, g in groups.items():
    e = np.array([[float(x) for x in s.split('/')] for s in g.val_f1_per_epoch]); print(f"{n:22s}", e.mean(0).round(4))
print("\nminutes per run (mean):", {n: round(g.minutes.mean(), 1) for n, g in groups.items()})
print("\ncollapsed run kept in the log:", h[(h['mode'] == 'context5') & (h.seed == 3)][["mode", "seed", "val_f1_per_epoch", "val_macro_f1"]].to_string(index=False))
