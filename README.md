# Does neighbouring context help find where the author changes?

Team 9 (QuadNLP), CSE 484 / CSE 654 Natural Language Processing, Fall 2026.

Controlled study on the **hard** level of the PAN 2025 Multi-Author Writing Style Analysis task:
does a fine-tuned DeBERTa-v3-base that also sees the neighbouring sentences beat the same model that sees only the sentence pair (macro-F1)?

**Answer: no. Context is significantly worse.** Hard test macro-F1, three seeds, 95% paired bootstrap over the 900 test documents:

| System | Input | Hard test macro-F1 (mean ± std) | 95% interval |
|---|---|---|---|
| Pair-only | `s_i [SEP] s_i+1` | **0.846 ± 0.004** | [0.838, 0.854] |
| Context (k = 1) | `s_i-1 [CTX] s_i [SEP] s_i+1 [CTX] s_i+2` | 0.825 ± 0.004 | [0.816, 0.833] |
| Gain (context − pair) | | **−2.15 points** | [−2.86, −1.43] |
| Published winner (Lin et al., 2025) | pair only | 0.830 | |

Decision rule (fixed in the proposal): the gain is real only if the mean gain is at least 1.0 point and the interval excludes zero.
The context model predicts too many changes (precision 0.63 against 0.72, recall 0.83 against 0.77). The deficit shrinks with
longer training (dev gap −2.7 points after 3 epochs, −0.9 after 5) but context never won in any setting.
The full write-up is the course report (separate file).

## Results at a glance

Test set (frozen; each saved model evaluated once):

| Level | Pair-only DeBERTa (3 seeds) | 95% interval | Published (Lin et al.) | Majority | TF-IDF |
|---|---|---|---|---|---|
| Easy | 0.960 ± 0.003 | [0.955, 0.964] | 0.958 | 0.439 | 0.824 |
| Medium | 0.836 ± 0.005 | [0.826, 0.846] | 0.823 | 0.440 | 0.686 |
| Hard | 0.846 ± 0.004 | [0.838, 0.854] | 0.830 | 0.453 | 0.675 |

Hard level, validation (best epoch, mean ± sample std, gap to pair-only with the same number of epochs). None of these was evaluated on test.

| System | Epochs | Seeds | Dev macro-F1 | Gap (points) |
|---|---|---|---|---|
| Pair-only | 3 | 3 | 0.8433 ± 0.005 | |
| Context k = 1 | 3 | 3 | 0.8161 ± 0.005 | −2.72 |
| Left-only | 3 | 3 | 0.8353 ± 0.002 | −0.80 |
| Right-only | 3 | 3 | 0.8435 ± 0.004 | +0.02 (seed 1 +1.07, seed 2 −0.45, seed 3 −0.56) |
| Context k = 2 | 3 | 1 | 0.8485 | +0.52 (one seed, inside the pair-only range) |
| Pair-only | 5 | 3 | 0.8436 ± 0.003 | |
| Context k = 1 | 5 | 3 | 0.8350 ± 0.005 | −0.86 |

Training instability: the first 5-epoch context run with seed 3 collapsed (loss stuck at 0.693, dev macro-F1 0.47).
It is kept in `results/results.csv` as `context5` seed 3, excluded from the means, and was repeated as `context5_rerun` seed 3 (dev 0.8337).

## Repository layout

```
src/01_data.py            build pairs.csv from the PAN25 files
src/train_lib.py          shared training code (all experiments use the same settings)
train/01 ... 09           one script per experiment (see table below)
eval/01_test_hard.py      test evaluation of the saved pair-only and context models + paired bootstrap (GPU)
eval/02_error_analysis_dev.py   pair-only error analysis on validation predictions
eval/03_error_analysis_test.py  test error analysis, pair-only vs context
eval/04_threshold_check.py      post-hoc threshold check (validation threshold applied to test)
eval/05_bootstrap_from_preds.py recompute every test number and interval from the saved predictions (no GPU)
eval/06_summary_tables.py       validation tables from results.csv (no GPU)
results/results.csv       one row per run (level, mode, seed, epochs, per-epoch dev F1, minutes, test F1 where run)
results/test_results_hard.json  test macro-F1, intervals and the gain (output of eval/01)
results/test_error_categories.csv  error rates by subset (output of eval/03)
results/preds/            validation and test predictions of every run (prob1, pred, label per sentence pair)
results/logs/             printed output of the eval scripts and the log of the repeated run
```

## Experiments and run names

| Script | `mode` in results.csv | Input | Epochs | Seeds | Evaluated on test |
|---|---|---|---|---|---|
| `train/01_pair_hard.py` | `pair` | pair | 3 | 1–3 | yes (eval/01) |
| `train/02_context_hard.py` | `context` | k = 1 context | 3 | 1–3 | yes (eval/01) |
| `train/03_pair_easy_medium.py` | `pair` (easy, medium) | pair | 3 | 1–3 | yes (during training) |
| `train/04_left_context_hard.py` | `left3` | left context + pair | 3 | 1–3 | no |
| `train/05_right_context_hard.py` | `right3` | pair + right context | 3 | 1–3 | no |
| `train/06_pair_5epochs_hard.py` | `pair5` | pair | 5 | 1–3 | no |
| `train/07_context_5epochs_hard.py` | `context5` | k = 1 context | 5 | 1–3 (seed 3 collapsed) | no |
| `train/08_context_5epochs_rerun.py` | `context5_rerun` | k = 1 context | 5 | 3 | no |
| `train/09_context_k2_hard.py` | `ctx2_3` | k = 2 context | 3 | 1 | no |

All runs use the same settings: DeBERTa-v3-base, learning rate 2e-5, warm-up 10% of steps, batch size 16, maximum length 256,
class-weighted cross-entropy (weights about 0.60 and 2.90 on hard), fp16 mixed precision, best epoch by dev macro-F1, new token `[CTX]`
initialised from `[SEP]` and added in every mode, so the vocabulary is the same for all systems. Only the input text changes.

## Reproduce

Data: PAN25 multi-author writing style analysis, version 4, https://doi.org/10.5281/zenodo.20502645 (CC BY 4.0). It is not included.
Unzip it to `/kaggle/working/data/{easy,medium,hard}/{train,validation,test}/` and set `WORK_DIR` if you use another folder.

```
pip install -r requirements.txt
python src/01_data.py                    # pairs.csv; expected hard test: 11,077 pairs, 900 documents

# training (one T4 GPU, Python 3.13; a finished run is skipped when its val prediction file exists)
python train/01_pair_hard.py             # ~27 min per seed
python train/02_context_hard.py          # ~42 min per seed
python train/03_pair_easy_medium.py      # ~30 min per seed and level
python train/04_left_context_hard.py ... python train/09_context_k2_hard.py     # ablations (validation only)

# test (GPU): needs the saved models from train/01 and train/02
python eval/01_test_hard.py              # test macro-F1, 95% paired bootstrap, writes test_results.json

# no GPU needed: everything below uses the saved predictions
python eval/05_bootstrap_from_preds.py --preds results/preds     # reproduces results/test_results_hard.json
python eval/06_summary_tables.py --results results/results.csv
python eval/03_error_analysis_test.py --pairs pairs.csv --preds results/preds --out results
python eval/04_threshold_check.py --preds results/preds
python eval/02_error_analysis_dev.py --pairs pairs.csv --preds results/preds
```

## What was checked, and what was not

- `eval/05_bootstrap_from_preds.py` reproduces every number in `results/test_results_hard.json` and the easy and medium pair-only intervals from the saved predictions.
- `eval/03`, `eval/04` and `eval/06` were run on the saved files; their output is in `results/logs/`.
- The experiments were originally run as notebook cells on Kaggle. The scripts in `train/` are the same code moved into `src/train_lib.py` with one wrapper per experiment;
  they were checked for syntax but **not re-run from scratch after this restructuring**. If a script fails, compare it with the settings above and with `results/results.csv`.
- Test predictions of the hard pair-only and context models come from `eval/01_test_hard.py`, which loads the saved models. The saved models are not in this repository (about 700 MB each).
- Left-only, right-only, k = 2 and five-epoch results are validation results from one to three seeds and are not claims about the test set.

## Environment

Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, scikit-learn 1.6.1, pandas 2.3.3. One NVIDIA T4 on Kaggle.

## Team

Şevval İlhan and Mustafa Berk Keleş (research leads), Abdullah Sağlam, Ömer Faruk Gürsel.
We used Claude (Anthropic) for code, analysis and drafting; the team checked the numbers.
