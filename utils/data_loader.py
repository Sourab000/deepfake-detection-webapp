import os
import cv2
import numpy as np
import pandas as pd
from utils.preprocessing import preprocess_frames


def load_dataset(dataset_path, max_videos=100, max_frames=50,
                 prefer_extracted_faces=True, target_size=(128, 128)):

    """
    Loads dataset from extracted faces or raw videos.

    Returns
    -------
    X : numpy array (samples, frames, H, W, C)
    y : numpy array (samples,)
    """

    X, y = [], []
    labels = {"real": 0, "fake": 1}

    # folder containing extracted faces
    faces_dir = os.path.join("data", "ffpp_faces128")
    summary_csv = os.path.join(faces_dir, "summary.csv")

    # --------------------------------------------------
    # LOAD EXTRACTED FACES
    # --------------------------------------------------
    if prefer_extracted_faces and os.path.exists(summary_csv):

        print("[INFO] Loading extracted faces...")
        df = pd.read_csv(summary_csv)

        for i, row in df.iterrows():

            if i >= max_videos:
                break

            label = 0 if row["class"] == "real" else 1

            video_name = row["video"].replace(".mp4", "")
            frames = []

            for j in range(1, max_frames + 1):

                # try two common naming patterns
                path1 = os.path.join(faces_dir, video_name, f"frame{j}.jpg")
                path2 = os.path.join(faces_dir, video_name, f"frame_{j:04d}.jpg")

                img_path = None

                if os.path.exists(path1):
                    img_path = path1
                elif os.path.exists(path2):
                    img_path = path2

                if img_path is not None:
                    frame = cv2.imread(img_path)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, target_size)
                    frames.append(frame)

            if len(frames) > 0:
                X.append(np.array(frames))
                y.append(label)

    # --------------------------------------------------
    # LOAD RAW VIDEOS (fallback)
    # --------------------------------------------------
    else:

        print("[INFO] Loading raw videos...")

        for label_name, label_idx in labels.items():

            folder = os.path.join(dataset_path, label_name)

            if not os.path.exists(folder):
                continue

            for i, video_file in enumerate(os.listdir(folder)):

                if i >= max_videos:
                    break

                video_path = os.path.join(folder, video_file)
                frames = []

                cap = cv2.VideoCapture(video_path)
                count = 0

                while cap.isOpened() and count < max_frames:

                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, target_size)

                    frames.append(frame)
                    count += 1

                cap.release()

                if len(frames) > 0:
                    X.append(np.array(frames))
                    y.append(label_idx)

    # convert to numpy
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print(f"[INFO] Loaded samples: {len(X)}")

    return X, y


def load_single_video(path, max_frames=50, target_size=(128, 128)):

    """Load a single video for prediction"""

    cap = cv2.VideoCapture(path)

    frames = []
    count = 0

    while cap.isOpened() and count < max_frames:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, target_size)

        frames.append(frame)
        count += 1

    cap.release()

    return frames