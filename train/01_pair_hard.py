"""Pair-only DeBERTa, hard level, 3 epochs (baseline).

Input: s_i [SEP] s_i+1. Validation predictions are written here; test predictions come from eval/01_test_hard.py (saved models are needed).
Run:  python train/01_pair_hard.py [--seeds 1 2 3]
Approx. time on one T4: ~27 min per seed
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
    run_experiments(level, [("pair", "pair_a", "pair_b", 3, s) for s in a.seeds],
                    predict_test=False)
