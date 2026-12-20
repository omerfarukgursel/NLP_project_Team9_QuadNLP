"""Context DeBERTa (k = 1), hard level, 3 epochs (the main comparison).

Input: s_i-1 [CTX] s_i [SEP] s_i+1 [CTX] s_i+2. Test predictions come from eval/01_test_hard.py.
Run:  python train/02_context_hard.py [--seeds 1 2 3]
Approx. time on one T4: ~42 min per seed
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
    run_experiments(level, [("context", "ctx_a", "ctx_b", 3, s) for s in a.seeds],
                    predict_test=False)
