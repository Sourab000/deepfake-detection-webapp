import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

MODEL_PATH = "model/best_model.keras"
DATASET_PATH = "data/ffpp_faces128_test"

MAX_FRAMES = 50
TARGET_SIZE = (128,128)


def load_ffpp_dataset(dataset_path):

    X = []
    y = []

    for method in os.listdir(dataset_path):

        method_path = os.path.join(dataset_path, method)

        if not os.path.isdir(method_path):
            continue

        label = 0 if method == "original" else 1

        for compression in os.listdir(method_path):

            compression_path = os.path.join(method_path, compression)

            if not os.path.isdir(compression_path):
                continue

            for video_folder in os.listdir(compression_path):

                video_path = os.path.join(compression_path, video_folder)

                if not os.path.isdir(video_path):
                    continue

                frames = []

                frame_files = sorted(os.listdir(video_path))[:MAX_FRAMES]

                for frame_file in frame_files:

                    if not frame_file.endswith(".jpg"):
                        continue

                    frame_path = os.path.join(video_path, frame_file)

                    frame = cv2.imread(frame_path)

                    if frame is None:
                        continue

                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, TARGET_SIZE)

                    frames.append(frame)

                # Skip if no frames
                if len(frames) == 0:
                    continue

                # Pad frames if less than MAX_FRAMES
                while len(frames) < MAX_FRAMES:
                    frames.append(frames[-1])

                frames = frames[:MAX_FRAMES]

                X.append(np.array(frames))
                y.append(label)

    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y)

    return X, y


def main():

    print("[INFO] Loading model...")
    model = load_model(MODEL_PATH)

    print("[INFO] Loading dataset...")
    X, y = load_ffpp_dataset(DATASET_PATH)

    print("[INFO] Samples loaded:", len(X))

    if len(X) == 0:
        print("Dataset loading failed")
        return

    print("[INFO] Running predictions...")

    y_pred = model.predict(X)

    y_pred_classes = np.argmax(y_pred, axis=1)
    y_pred_prob = y_pred[:,1]

    accuracy = np.mean(y_pred_classes == y)

    print("\n========== MODEL PERFORMANCE ==========")

    print("\nAccuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y, y_pred_classes))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y, y_pred_classes)
    print(cm)

    fpr, tpr, _ = roc_curve(y, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    print("\nROC AUC:", roc_auc)


if __name__ == "__main__":
    main()