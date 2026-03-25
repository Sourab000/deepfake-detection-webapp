# train.py
import os
import numpy as np
from tensorflow.keras import callbacks
from utils.data_loader import load_dataset
from utils.preprocessing import preprocess_frames
from utils.model_builder import build_model

DATASET_PATH = "dataset"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")

def main():
    print("[INFO] Loading dataset (will prefer extracted faces if available)...")
    X, y = load_dataset(DATASET_PATH, max_videos=100, max_frames=50, prefer_extracted_faces=True)
    # Normalize
    X = np.array([preprocess_frames(frames) for frames in X], dtype=np.float32)

    print(f"[INFO] Data shape: {X.shape}  labels: {y.shape}")

    print("[INFO] Building model...")
    # Input shape is (T, H, W, C)
    T, H, W, C = X.shape[1], X.shape[2], X.shape[3], X.shape[4]
    model = build_model(input_shape=(T, H, W, C))
    model.summary()

    os.makedirs(MODEL_DIR, exist_ok=True)
    cb = [
        callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    print("[INFO] Training...")
    history = model.fit(
        X, y,
        epochs=20,
        batch_size=2,
        validation_split=0.2,
        callbacks=cb,
        verbose=1
    )

    print(f"[INFO] Best model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
