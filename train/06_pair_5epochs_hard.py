"""Pair-only, hard level, 5 epochs (training-length ablation, validation only).

Same as 01 but five epochs.
Run:  python train/06_pair_5epochs_hard.py [--seeds 1 2 3]
Approx. time on one T4: ~45 min per seed
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # keep these lines first
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
from train_lib import run_experiments

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
a = ap.parse_args()

LEVELS = ['hard']
for level in LEVELS:
    run_experiments(level, [("pair5", "pair_a", "pair_b", 5, s) for s in a.seeds],
                    predict_test=False)
