# tools/find_best_threshold_from_csv.py
import sys
from pathlib import Path
# ensure project root in path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

CSV = Path("tools/ffpp_score_samples.csv")
if not CSV.exists():
    print("ERROR: CSV not found. Run tools/collect_scores_sample.py first.")
    sys.exit(1)

df = pd.read_csv(CSV)
# adapt folders that mean real (common names)
real_folders = {"original", "originals", "real"}
df["gt"] = df["folder"].apply(lambda x: 0 if x.lower() in real_folders else 1)

y_true = df["gt"].values
scores = df["p_fake"].values

thrs = np.linspace(0.0,1.0,101)
best_f1 = -1.0
best_t = 0.5
best_stats = None
for t in thrs:
    y_pred = (scores >= t).astype(int)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    if f1 > best_f1:
        prec,rec,f1s,_ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        best_f1 = f1
        best_t = t
        best_stats = (prec, rec, f1s)

print("Best threshold by F1:", best_t, "F1:", best_f1, "prec,rec,f1:", best_stats)

yb = (scores >= best_t).astype(int)
cm = confusion_matrix(y_true, yb, labels=[0,1])
print("\nConfusion matrix (rows=GT [real,fake], cols=PRED [real,fake]):")
print(cm)

# show per-folder mean for context
for k, g in df.groupby("folder"):
    print(f"{k:15s} mean_p_fake={g['p_fake'].mean():.4f} n={len(g)}")
