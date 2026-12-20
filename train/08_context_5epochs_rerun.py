"""Repeat of the collapsed 5-epoch context run (seed 3).

Same configuration as 07, saved under the name context5_rerun so that the collapsed record stays in results.csv. The repeat trained normally (dev macro-F1 0.8337). If seed 3 collapses again, run with --seeds 4.
Run:  python train/08_context_5epochs_rerun.py [--seeds 1 2 3]
Approx. time on one T4: ~70 min
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # keep these lines first
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
from train_lib import run_experiments

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[3])
a = ap.parse_args()

LEVELS = ['hard']
for level in LEVELS:
    run_experiments(level, [("context5_rerun", "ctx_a", "ctx_b", 5, s) for s in a.seeds],
                    predict_test=False)
