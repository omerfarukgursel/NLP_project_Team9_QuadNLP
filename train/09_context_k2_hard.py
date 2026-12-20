"""Two-sentence context window (k = 2), hard level, 3 epochs (ablation, validation only).

Input: two sentences before and two after the pair, joined with [CTX]. We ran seed 1 only.
Run:  python train/09_context_k2_hard.py [--seeds 1 2 3]
Approx. time on one T4: ~56 min per seed
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # keep these lines first
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
from train_lib import run_experiments

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[1])
a = ap.parse_args()

LEVELS = ['hard']
for level in LEVELS:
    run_experiments(level, [("ctx2_3", "ctx2_a", "ctx2_b", 3, s) for s in a.seeds],
                    predict_test=False)
