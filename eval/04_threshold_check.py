"""Post-hoc check: pick a decision threshold per seed on VALIDATION, apply it to TEST.
Shows that moving the threshold does not close the context-vs-pair gap. Not part of the main result.
Run: python eval/04_threshold_check.py [--preds preds/]"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
ap = argparse.ArgumentParser(); ap.add_argument("--preds", default=os.environ.get("WORK_DIR", "/kaggle/working") + "/preds")
A = ap.parse_args()
ths=np.round(np.arange(0.05,0.96,0.01),2)
out={}
for m in ("pair","context"):
    fs_def=[];fs_tuned=[];tl=[]
    for s in (1,2,3):
        v=pd.read_csv(f"{A.preds}/val_hard_{m}_s{s}.csv"); t=pd.read_csv(f"{A.preds}/test_hard_{m}_s{s}.csv")
        sc=[f1_score(v.label,(v.prob1>=h).astype(int),average="macro") for h in ths]
        h=ths[int(np.argmax(sc))]; tl.append(h)
        fs_def.append(f1_score(t.label,t.pred,average="macro"))
        fs_tuned.append(f1_score(t.label,(t.prob1>=h).astype(int),average="macro"))
    out[m]=(tl,fs_def,fs_tuned)
    print(m,"dev-tuned thr",tl,"test default",np.round(fs_def,4),round(np.mean(fs_def),4),"tuned",np.round(fs_tuned,4),round(np.mean(fs_tuned),4))
print("gain at tuned thr", round(np.mean(out['context'][2])-np.mean(out['pair'][2]),4))
