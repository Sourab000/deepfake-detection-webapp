# train_mtl.py — Multi-task Deepfake Detector (MobileNetV2 backbone) — stable on Py 3.13/Keras 3
import time
from pathlib import Path
import pandas as pd
import tensorflow as tf

from data.tf_ffpp_loader import make_ffpp_dataset
from utils.model_builder import build_mtl_model

# =====================================
# 0) GPU Setup
# =====================================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
        print(f"✅ Using GPU: {gpus[0].name}")
    except RuntimeError as e:
        print("⚠️ GPU setup error:", e)
else:
    print("⚠️ No GPU detected, running on CPU")

# =====================================
# 1) Paths and Hyperparameters
# =====================================
MODEL_DIR = Path("model"); MODEL_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR  = Path("runs");  RUNS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR   = RUNS_DIR / f"mtl_{int(time.time())}"
print(f"🧭 TensorBoard log dir: {LOG_DIR}")

CSV    = "labels/ffpp_manifest.csv"
IMG    = (128, 128)
BATCH  = 64
EPOCHS = 12
PHASE1 = 3   # frozen backbone
PHASE2 = EPOCHS - PHASE1

# =====================================
# 2) Dataset
# =====================================
train_ds = make_ffpp_dataset(CSV, "train", IMG, BATCH, shuffle=True,  multi_task=True)
val_ds   = make_ffpp_dataset(CSV, "val",   IMG, BATCH, shuffle=False, multi_task=True)
test_ds  = make_ffpp_dataset(CSV, "test",  IMG, BATCH, shuffle=False, multi_task=True)

# Quick batch check
for x, y, w in train_ds.take(1):
    y_bin, y_method = y
    w_bin, w_method = w
    print("✅ Batch:",
          "x:", x.shape, "| y_bin:", y_bin.shape, "y_method:", y_method.shape,
          "| w_bin:", w_bin.shape, "w_method:", w_method.shape)
    break

# 3)Dataset stats & step caps (for speed on CPU)
# =====================================
df = pd.read_csv(CSV, usecols=["binary_label", "method_label", "split"])
train_df = df[df["split"] == "train"]
n0 = int((train_df["binary_label"] == 0).sum())
n1 = int((train_df["binary_label"] == 1).sum())
print(f"🧮 Train split → real: {n0}, fake: {n1}  (ratio {n1/max(1,n0):.2f}x)")

val_count = int((df["split"] == "val").sum())

# Fixed step caps for better coverage on balanced dataset
steps_per_epoch  = 1000  # was 700 before
validation_steps = 250  # was 200
 

print(f"🧩 steps/epoch={steps_per_epoch}, val_steps={validation_steps}")

# =====================================
# 4) Build Model (Phase 1: frozen backbone)
# =====================================
model = build_mtl_model(input_shape=(IMG[0], IMG[1], 3), n_methods=5, train_backbone=False)
# Build model
model = build_mtl_model(input_shape=(128,128,3), n_methods=5)

# 🧠 Resume from previous best model if it exists
from pathlib import Path
PREV_MODEL = Path("model/best_mtl.keras")
if PREV_MODEL.exists():
    print("🔁 Resuming fine-tuning from previous best model...")
    model.load_weights(str(PREV_MODEL))
else:
    print("⚠️ No previous model found — training from scratch.")

# Compile model
losses = {
    "bin": tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    "method": tf.keras.losses.CategoricalCrossentropy()
}

losses = {
    "bin": tf.keras.losses.BinaryCrossentropy(),
    "method": tf.keras.losses.CategoricalCrossentropy()
}
loss_weights = {"bin": 1.0, "method": 1.0}

def compile_with(lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=losses,
        loss_weights=loss_weights,
        metrics={
            "bin":    [tf.keras.metrics.AUC(name="auc"),
                       tf.keras.metrics.BinaryAccuracy(name="acc")],
            "method": [tf.keras.metrics.CategoricalAccuracy(name="m_acc")]
        }
    )

compile_with(3e-4)

def make_callbacks(log_dir_suffix):
    log_dir = str(LOG_DIR)  # keep same TB run across phases
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_mtl.keras"),  # native Keras format (no HDF5)
            monitor="val_bin_auc", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_bin_auc", mode="max", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_bin_auc", mode="max",
            factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=log_dir)
    ]

# =====================================
# 5) Phase 1 Training (fresh callbacks list)
# =====================================
print("🚀 Phase 1: training with frozen backbone")
callbacks_p1 = make_callbacks("p1")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    callbacks=callbacks_p1,
    verbose=1
)

# =====================================
# 6) Phase 2 Fine-tuning (fresh callbacks list)
# =====================================
print("🔓 Unfreezing backbone for fine-tuning…")
for layer in model.layers:
    if "mobilenet" in layer.name.lower():
        layer.trainable = True

compile_with(1e-4)  # lower LR for fine-tune

print("🚀 Phase 2: fine-tuning")
callbacks_p2 = make_callbacks("p2")
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    initial_epoch=history1.epoch[-1] + 1 if history1.epoch else 0,
    epochs=PHASE1 + PHASE2,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    callbacks=callbacks_p2,
    verbose=1
)

# =====================================
# 7) Save and Evaluate
# =====================================
model.save(str(MODEL_DIR / "mtl_last.keras"))  # native Keras format
print("📊 Evaluating on test split…")
metrics = model.evaluate(test_ds, return_dict=True)
print("✅ Test metrics:", metrics)

print("\n🎉 Done!")
print("📁 Best model:", MODEL_DIR / "best_mtl.keras")
print("📁 Last model:", MODEL_DIR / "mtl_last.keras")
print("📈 TensorBoard: runs  →  tensorboard --logdir runs --port 6006")
