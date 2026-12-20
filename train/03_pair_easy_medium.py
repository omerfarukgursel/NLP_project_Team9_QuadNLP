"""Pair-only DeBERTa on the easy and medium levels, 3 epochs.

Same settings as the hard baseline. Test predictions are written during training (these levels have no ablations).
Run:  python train/03_pair_easy_medium.py [--seeds 1 2 3]
Approx. time on one T4: ~28-31 min per seed and level
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # keep these lines first
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
from train_lib import run_experiments

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
a = ap.parse_args()

LEVELS = ['easy', 'medium']
for level in LEVELS:
    run_experiments(level, [("pair", "pair_a", "pair_b", 3, s) for s in a.seeds],
                    predict_test=True)
