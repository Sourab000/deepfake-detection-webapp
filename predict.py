import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from utils.preprocessing import preprocess_video

# Load trained model
MODEL_PATH = "model/best_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Prediction for a single video
def predict_video(filepath):
    cap = cv2.VideoCapture(filepath)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        print("[ERROR] No frames extracted from video!")
        return None, None, None

    X = np.expand_dims(preprocess_frames(frames), axis=0)
    preds = model.predict(X)[0]
    label = "REAL" if preds[0] > preds[1] else "FAKE"
    confidence = float(max(preds))
    return label, confidence, preds



# Batch prediction for a folder
def predict_folder(folder_path, evaluate=False):
    results = []
    y_true, y_pred = [], []

    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith((".mp4", ".avi", ".mov", ".mkv")):
                video_path = os.path.join(root, file)
                label, confidence, preds = predict_video(video_path)
                if label:
                    results.append((file, label, confidence, preds))

                    # For evaluation
                    if evaluate:
                        true_label = "Real" if "real" in root.lower() else "Fake"
                        y_true.append(true_label)
                        y_pred.append(label)

    # Print results
    for file, label, confidence, preds in results:
        print(f"{file} → {label} (Confidence: {confidence:.2f}) "
              f"[Real={preds[0]:.2f}, Fake={preds[1]:.2f}]")

    # Evaluation mode
    if evaluate and y_true:
        print("\n[METRICS]")
        print(classification_report(y_true, y_pred, target_names=["Real", "Fake"]))
        print("[CONFUSION MATRIX]")
        print(confusion_matrix(y_true, y_pred))

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Deepfake Video Prediction")
    parser.add_argument("--file", type=str, help="Path to a single video file")
    parser.add_argument("--folder", type=str, help="Path to a folder of videos")
    parser.add_argument("--eval", action="store_true", help="Evaluate accuracy if folder has real/fake subfolders")
    args = parser.parse_args()

    if args.file:
        label, confidence, preds = predict_video(args.file)
        if label:
            print(f"{os.path.basename(args.file)} → {label} "
                  f"(Confidence: {confidence:.2f}) "
                  f"[Real={preds[0]:.2f}, Fake={preds[1]:.2f}]")
        else:
            print("Error: Could not process video.")

    elif args.folder:
        predict_folder(args.folder, evaluate=args.eval)

    else:
        print("Error: Please provide either --file or --folder argument.")
