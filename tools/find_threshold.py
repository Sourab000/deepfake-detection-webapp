# tools/find_threshold.py
"""
Utility script to find the optimal binary classification threshold
for your Deepfake MTL model using F1-score on the validation set.

Usage:
> python tools/find_threshold.py
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import numpy as np
import tensorflow as tf
import pandas as pd
from data.tf_ffpp_loader import make_ffpp_dataset

CSV_PATH = "labels/ffpp_manifest.csv"
MODEL_PATH = "model/best_mtl.keras"

print("🧠 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
val_ds = make_ffpp_dataset(CSV_PATH, "val", (128,128), 64, shuffle=False, multi_task=True)

print("📊 Collecting predictions...")
y_true, y_score = [], []

for x, y, _ in val_ds:
    y_bin, _ = y
    preds, _ = model.predict(x, verbose=0)
    y_true.append(y_bin.numpy().reshape(-1))
    y_score.append(preds.reshape(-1))

y_true = np.concatenate(y_true)
y_score = np.concatenate(y_score)

print(f"✅ Collected {len(y_true)} validation samples.")

best_t, best_f1 = 0.5, -1
for t in np.linspace(0.2, 0.8, 61):
    y_pred = (y_score >= t).astype(int)
    tp = np.sum((y_pred==1)&(y_true==1))
    fp = np.sum((y_pred==1)&(y_true==0))
    fn = np.sum((y_pred==0)&(y_true==1))
    prec = tp/(tp+fp+1e-9)
    rec = tp/(tp+fn+1e-9)
    f1 = 2*prec*rec/(prec+rec+1e-9)
    if f1 > best_f1:
        best_f1, best_t = f1, t

print("===================================")
print(f"🏁 Best threshold by F1-score: {best_t:.3f}")
print(f"📈 Best F1-score: {best_f1:.3f}")
print("===================================")
