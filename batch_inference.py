# batch_inference.py
import os
import numpy as np
from tensorflow.keras.models import load_model
from utils.data_loader import load_dataset
from utils.preprocessing import preprocess_frames

UPLOAD_DIR = "upload"
MODEL_PATH = "model/best_model.keras"

def predict_video(video_path, model):
    """Load a single video, preprocess, and predict."""
    X, _ = load_dataset(video_path, max_videos=1, max_frames=50, prefer_extracted_faces=True)
    X = np.array([preprocess_frames(frames) for frames in X], dtype=np.float32)

    preds = model.predict(X)
    avg_pred = np.mean(preds, axis=0)  # average across frames
    label = "Real" if avg_pred[0] > avg_pred[1] else "Fake"
    confidence = float(np.max(avg_pred))
    return label, confidence

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        return

    model = load_model(MODEL_PATH)
    print(f"[INFO] Loaded model from {MODEL_PATH}")

    if not os.path.exists(UPLOAD_DIR):
        print(f"[ERROR] Upload folder '{UPLOAD_DIR}' does not exist.")
        return

    videos = [os.path.join(UPLOAD_DIR, f) for f in os.listdir(UPLOAD_DIR) if f.endswith(".mp4")]
    if not videos:
        print(f"[INFO] No .mp4 files found in '{UPLOAD_DIR}'. Place videos there for testing.")
        return

    print(f"[INFO] Found {len(videos)} video(s) for inference.\n")

    for video in videos:
        print(f"[PREDICT] Processing {os.path.basename(video)} ...")
        try:
            label, confidence = predict_video(video, model)
            print(f"Result: {label} (Confidence: {confidence:.2f})\n")
        except Exception as e:
            print(f"[ERROR] Failed on {video}: {e}")

if __name__ == "__main__":
    main()
