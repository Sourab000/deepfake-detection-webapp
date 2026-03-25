# utils/face_extractor.py
import os
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

# --------- SETTINGS ---------
DATASET_DIR = Path("dataset")                 # where your videos are
OUTPUT_DIR = Path("outputs") / "faces"        # where cropped faces will be written
FRAME_STEP = 5                                 # take 1 frame every N frames
MAX_FRAMES_PER_VIDEO = 50                      # upper limit to keep things light
FACE_SIZE = 128                                # output face size (HxW)
MARGIN = 0.25                                  # 25% margin around the face box
# ----------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def largest_box(boxes) -> Optional[Tuple[int, int, int, int]]:
    if len(boxes) == 0:
        return None
    areas = [w*h for (x, y, w, h) in boxes]
    return boxes[int(np.argmax(areas))]

def detect_and_crop_face(frame: np.ndarray, face_cascade) -> Optional[np.ndarray]:
    """Return a cropped face (BGR) resized to FACE_SIZE, or None if no face."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # tuneable params
    boxes = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32)
    )
    best = largest_box(boxes)
    if best is None:
        return None

    x, y, w, h = best

    # add margin
    mx = int(MARGIN * w)
    my = int(MARGIN * h)
    x0 = max(x - mx, 0)
    y0 = max(y - my, 0)
    x1 = min(x + w + mx, frame.shape[1])
    y1 = min(y + h + my, frame.shape[0])

    face = frame[y0:y1, x0:x1]
    if face.size == 0:
        return None
    face = cv2.resize(face, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    return face

def process_one_video(video_path: Path, out_dir: Path, face_cascade) -> int:
    """Extract faces from a single video. Returns number of face frames saved."""
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {video_path}")
        return 0

    saved = 0
    idx = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STEP == 0 and saved < MAX_FRAMES_PER_VIDEO:
            crop = detect_and_crop_face(frame, face_cascade)
            if crop is not None:
                fname = out_dir / f"frame_{idx:04d}.jpg"
                cv2.imwrite(str(fname), crop)
                saved += 1
                idx += 1

        frame_idx += 1
        if saved >= MAX_FRAMES_PER_VIDEO:
            break

    cap.release()
    return saved

def main():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        raise FileNotFoundError("OpenCV Haarcascade not found.")
    face_cascade = cv2.CascadeClassifier(str(cascade_path))

    classes = ["real", "fake"]
    summary = []
    no_face_videos = []

    for cls in classes:
        src_dir = DATASET_DIR / cls
        if not src_dir.exists():
            print(f"[WARN] Missing folder: {src_dir} (skipping)")
            continue

        videos = [p for p in src_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
        print(f"[INFO] {cls.upper()}: found {len(videos)} videos")

        for v in videos:
            out_dir = OUTPUT_DIR / cls / v.stem
            saved = process_one_video(v, out_dir, face_cascade)
            summary.append((cls, v.name, saved))
            if saved == 0:
                no_face_videos.append(str(v))
            print(f"   - {v.name}: {saved} face frames")

    # Write summary files
    ensure_dir(OUTPUT_DIR)
    # csv summary
    csv_path = OUTPUT_DIR / "summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("class,video,faces_saved\n")
        for cls, vid, cnt in summary:
            f.write(f"{cls},{vid},{cnt}\n")

    # list of videos with no faces
    if no_face_videos:
        with open(OUTPUT_DIR / "no_face_videos.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(no_face_videos))

    print("\n[DONE] Face extraction complete.")
    print(f"Saved faces under: {OUTPUT_DIR}")
    print(f"Summary CSV: {csv_path}")
    if no_face_videos:
        print(f"Videos with NO faces: {len(no_face_videos)} (see no_face_videos.txt)")

if __name__ == "__main__":
    main()
