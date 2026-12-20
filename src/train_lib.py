"""Shared training code for every experiment in this project.

Each script in train/ is a thin wrapper that picks (name, input columns, epochs, seeds) and calls
run_experiments(). All experiments use the SAME settings; only the input text changes:

    lr 2e-5, warm-up 10% of steps, batch 16, max length 256, class-weighted cross-entropy,
    fp16 mixed precision (weights loaded in fp32), best epoch by validation macro-F1.

Input columns of pairs.csv (built by src/01_data.py):
    pair_a, pair_b   : s_i                          | s_i+1                     (pair-only)
    ctx_a,  ctx_b    : s_i-1 [CTX] s_i              | s_i+1 [CTX] s_i+2         (context k=1)
    left  = ctx_a + pair_b,   right = pair_a + ctx_b
    ctx2_a, ctx2_b   : two sentences on each side (built here by add_k2)

Outputs (WORK_DIR, default /kaggle/working):
    results.csv                    one row per run
    preds/val_{level}_{name}_s{seed}.csv     validation predictions
    preds/test_{level}_{name}_s{seed}.csv    test predictions (only if predict_test=True)
    models/{level}_{name}_s{seed}/           best checkpoint + tokenizer
A finished run is skipped when its validation prediction file exists, so an interrupted
job can simply be started again.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"      # one GPU only; must be set before torch is imported
import gc, time, shutil, random
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)

WORK = os.environ.get("WORK_DIR", "/kaggle/working")
CSV, R = f"{WORK}/pairs.csv", f"{WORK}/results.csv"
P, M = f"{WORK}/preds", f"{WORK}/models"
MODEL = "microsoft/deberta-v3-base"


def add_k2(df):
    """Add ctx2_a / ctx2_b: two sentences of context on each side of the pair."""
    df = df.copy(); df["ctx2_a"] = ""; df["ctx2_b"] = ""
    for _, g in df.groupby(["split", "doc"], sort=False):
        g = g.sort_values("pos")
        sents = list(g.pair_a) + [g.pair_b.iloc[-1]]
        for idx, i in zip(g.index, g.pos):
            prev2 = " ".join(sents[max(0, i - 2):i]); nxt2 = " ".join(sents[i + 2:i + 4])
            df.at[idx, "ctx2_a"] = f"{prev2} [CTX] {sents[i]}".strip()
            df.at[idx, "ctx2_b"] = f"{sents[i + 1]} [CTX] {nxt2}".strip()
    return df


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run_experiments(level, runs, predict_test=False, save_model=True):
    """runs: list of (name, colA, colB, epochs, seed)."""
    assert torch.cuda.device_count() == 1, "More than one GPU visible: restart the session."
    os.makedirs(P, exist_ok=True); os.makedirs(M, exist_ok=True)
    df_all = pd.read_csv(CSV, keep_default_na=False)
    df_all = df_all[df_all.level == level].reset_index(drop=True)
    if any(r[1].startswith("ctx2") for r in runs):
        df_all = add_k2(df_all)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.add_special_tokens({"additional_special_tokens": ["[CTX]"]})   # added in EVERY mode, incl. pair-only

    def make(d, colA, colB):
        ds = Dataset.from_pandas(d[[colA, colB, "label"]])
        return ds.map(lambda b: tok(b[colA], b[colB], truncation=True, max_length=256),
                      batched=True, remove_columns=[colA, colB])

    def run(name, colA, colB, epochs, seed):
        tag = f"{level}_{name}_s{seed}"
        t0 = time.time(); set_seed(seed)
        tr = df_all[df_all.split == "train"].reset_index(drop=True)
        va = df_all[df_all.split == "validation"].reset_index(drop=True)
        te = df_all[df_all.split == "test"].reset_index(drop=True)
        print(f"\n=== {tag} | {colA}+{colB} | {epochs} epoch | train {len(tr)} val {len(va)} ===")
        ds_tr, ds_va = make(tr, colA, colB), make(va, colA, colB)
        trunc = float(np.mean([len(x) >= 256 for x in ds_tr["input_ids"]]))
        print("share of truncated training inputs:", round(trunc, 4))
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, dtype=torch.float32)
        model.resize_token_embeddings(len(tok))
        with torch.no_grad():                                           # [CTX] starts as a copy of [SEP]
            emb = model.get_input_embeddings().weight
            emb[tok.convert_tokens_to_ids("[CTX]")] = emb[tok.sep_token_id].clone()
        cnt = np.bincount(tr.label.values, minlength=2)
        w = torch.tensor(len(tr) / (2 * cnt), dtype=torch.float)       # about [0.60, 2.90] on hard

        class WTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels = inputs.pop("labels")
                out = model(**inputs)
                loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w.to(out.logits.device))
                return (loss, out) if return_outputs else loss

        def metrics(p):
            return {"macro_f1": f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")}

        args = TrainingArguments(
            output_dir=f"{WORK}/out_{tag}",
            learning_rate=2e-5, num_train_epochs=epochs,
            per_device_train_batch_size=16, per_device_eval_batch_size=64,
            weight_decay=0.0, warmup_steps=0.1,
            eval_strategy="epoch", save_strategy="epoch",
            load_best_model_at_end=True, metric_for_best_model="macro_f1",
            save_total_limit=1, save_only_model=True,
            fp16=True, seed=seed, report_to="none", logging_steps=200)
        trainer = WTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                           processing_class=tok, compute_metrics=metrics)
        trainer.train()

        row = {"level": level, "mode": name, "seed": seed, "smoke": False, "epochs": epochs,
               "train_pairs": len(tr), "val_pairs": len(va), "steps": trainer.state.global_step,
               "gpus": torch.cuda.device_count(), "trunc_rate": round(trunc, 4)}
        parts = [("val", va)] + ([("test", te)] if predict_test else [])
        for split, part in parts:
            logits = trainer.predict(make(part, colA, colB)).predictions
            o = part[["level", "doc", "pos", "n_authors", "label"]].copy()
            o["prob1"] = torch.softmax(torch.tensor(logits), -1)[:, 1].numpy(); o["pred"] = logits.argmax(-1)
            row[f"{split}_macro_f1"] = round(f1_score(o.label, o.pred, average="macro"), 4)
            o.to_csv(f"{P}/{split}_{tag}.csv", index=False)       # val file written first: it marks the run as done
        row["val_f1_per_epoch"] = "/".join(str(round(h["eval_macro_f1"], 4))
                                           for h in trainer.state.log_history if "eval_macro_f1" in h)
        row["minutes"] = round((time.time() - t0) / 60, 1)
        res = pd.concat([pd.read_csv(R), pd.DataFrame([row])]) if os.path.exists(R) else pd.DataFrame([row])
        res.to_csv(R, index=False)
        print(row)
        if save_model:
            trainer.save_model(f"{M}/{tag}"); tok.save_pretrained(f"{M}/{tag}")
        shutil.rmtree(args.output_dir, ignore_errors=True)
        del trainer, model; gc.collect(); torch.cuda.empty_cache()

    for name, a, b, ep, seed in runs:
        if os.path.exists(f"{P}/val_{level}_{name}_s{seed}.csv"):
            print("skipped (already done):", name, seed); continue
        run(name, a, b, ep, seed)
    r = pd.read_csv(R)
    print(r[r.level == level][["mode", "seed", "epochs", "val_f1_per_epoch", "val_macro_f1", "minutes"]].tail(8).to_string())
    return r
