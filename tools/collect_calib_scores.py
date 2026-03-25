# tools/collect_calib_scores.py

from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

# -------------------------------------------------
# Ensure we can import data.tf_ffpp_loader
# (add project root to sys.path)
# -------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.tf_ffpp_loader import make_ffpp_dataset

OUT_NPZ = Path("tools/calib_scores.npz")
CSV = "labels/ffpp_manifest.csv"
IMG = (128, 128)
BATCH = 64


def main():
    print("🧠  Loading model...")
    model = tf.keras.models.load_model("model/best_mtl.keras")

    print("📀  Preparing validation dataset (no shuffle)...")
    ds_val = make_ffpp_dataset(
        CSV,
        split="val",
        image_size=IMG,
        batch_size=BATCH,
        shuffle=False,
        multi_task=True,
    )

    # If your dataset is .repeat(), cap it so we don't loop forever
    ds_val = ds_val.take(20000)

    y_true = []
    p_fake_raw = []

    print("📊  Collecting raw scores...")
    for step, (x, (y_bin, y_method), (w_bin, w_method)) in enumerate(ds_val):
        preds_bin, _ = model.predict(x, verbose=0)  # model output = (bin, method)

        yb = y_bin.numpy().reshape(-1)
        y_true.append(yb)

        preds_bin = preds_bin.reshape(-1)
        p_fake_raw.append(preds_bin)

    if not y_true:
        print("⚠️  No samples found! Check dataset paths.")
        return

    y_true = np.concatenate(y_true)
    p_fake_raw = np.concatenate(p_fake_raw)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, y_true=y_true, p_fake_raw=p_fake_raw)

    print(f"✅ Collected {len(y_true)} samples.")
    print(f"💾 Saved → {OUT_NPZ}")


if __name__ == "__main__":
    main()
