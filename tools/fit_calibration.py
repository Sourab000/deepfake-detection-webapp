# tools/fit_calibration.py
from pathlib import Path
import numpy as np

IN_NPZ = Path("tools/calib_scores.npz")
OUT_NPZ = Path("model/calibration.npz")


def bce_loss(y, p):
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    if not IN_NPZ.exists():
        print(f"❌ {IN_NPZ} not found. Run collect_calib_scores.py first.")
        return

    data = np.load(IN_NPZ)
    y_true = data["y_true"].astype(np.float32)
    p_raw = data["p_fake_raw"].astype(np.float32)

    # clean up extremes, get logits
    p_raw = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    logit = np.log(p_raw / (1.0 - p_raw))

    print(f"📦 Loaded {y_true.shape[0]} samples for calibration.")

    # ------------------------
    # 1D search for best T
    # ------------------------
    Ts = np.linspace(0.5, 3.0, 51)  # 0.5, 0.55, ..., 3.0
    best_T = 1.0
    best_loss = 1e9

    for T in Ts:
        p_T = 1.0 / (1.0 + np.exp(-logit / T))
        L = bce_loss(y_true, p_T)
        if L < best_loss:
            best_loss = L
            best_T = T

    # probabilities with best T
    p_best = 1.0 / (1.0 + np.exp(-logit / best_T))

    # ------------------------
    # Find best threshold on calibrated probs
    # ------------------------
    th_grid = np.linspace(0.3, 0.9, 61)
    best_f1 = 0.0
    best_thresh = 0.5
    best_prec = 0.0
    best_rec = 0.0

    for th in th_grid:
        pred = (p_best >= th).astype(np.int32)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())

        if tp + fp == 0 or tp + fn == 0:
            continue

        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = th
            best_prec = prec
            best_rec = rec

    print("====================================")
    print(f"🔥 Best temperature T = {best_T:.3f}")
    print(f"   BCE loss          = {best_loss:.4f}")
    print("------------------------------------")
    print(
        f"🏁 Best threshold (on calibrated p_fake): {best_thresh:.3f}\n"
        f"   F1={best_f1:.3f}, precision={best_prec:.3f}, recall={best_rec:.3f}"
    )

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        T=best_T,
        best_thresh=best_thresh,
        f1=best_f1,
        prec=best_prec,
        rec=best_rec,
    )
    print(f"💾 Saved calibration params to {OUT_NPZ}")


if __name__ == "__main__":
    main()
