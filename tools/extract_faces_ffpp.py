import os, glob, cv2, multiprocessing as mp
from pathlib import Path
from tqdm import tqdm

# =====================
# CONFIG
# =====================
SRC = Path("data/ffpp_videos_c23")     # Folder containing the 6 manipulation types
DST = Path("data/ffpp_faces128")       # Output cropped faces
COMP = "c23"
FRAMES_PER_VIDEO = 16
METHODS = ["original","Deepfakes","Face2Face","FaceSwap","NeuralTextures","FaceShifter"]

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if CASCADE.empty():
    raise RuntimeError("❌ Haar cascade failed to load. Check your OpenCV installation.")

# =====================
# HELPERS
# =====================

def sample_indices(total, k):
    if total <= k: return list(range(total))
    step = total / float(k)
    return [int(i * step) for i in range(k)]

def process_video(video_path_str):
    video_path = Path(video_path_str)
    method = video_path.parent.name
    vid_id = video_path.stem
    out_dir = DST / method / COMP / vid_id

    if out_dir.exists() and any(out_dir.glob("*.jpg")):
        return 0  # skip already processed

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if not cap.isOpened() or total == 0:
        cap.release()
        return 0

    idxs = sample_indices(total, FRAMES_PER_VIDEO)
    saved = 0

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(48,48))
        if len(faces) == 0:
            continue

        (x,y,w,h) = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)[0]
        cx, cy = x + w // 2, y + h // 2
        r = int(max(w,h)*0.7)
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(frame.shape[1], cx + r), min(frame.shape[0], cy + r)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop = cv2.resize(crop, (128,128))
        cv2.imwrite(str(out_dir / f"f{i:05d}.jpg"), crop)
        saved += 1

    cap.release()
    return saved

# =====================
# MAIN
# =====================

def main():
    print(">>> Starting MULTI-PROCESS face extraction for FF++ dataset")
    print(f"Using up to {mp.cpu_count()} CPU cores\n")

    all_videos = []
    for m in METHODS:
        vids = list((SRC / m).glob("*.mp4"))
        print(f"{m:15s}: {len(vids)} videos")
        all_videos.extend(vids)

    print(f"\nTotal videos to process: {len(all_videos)}")

    with mp.Pool(processes=max(1, mp.cpu_count() - 1)) as pool:
        results = list(tqdm(pool.imap_unordered(process_video, all_videos), total=len(all_videos), ncols=100))

    total_faces = sum(results)
    print("\n==========================")
    print("✅ Parallel Extraction Complete!")
    print(f"🎞️  Total videos processed: {len(all_videos)}")
    print(f"🧩  Total faces saved: {total_faces}")
    print(f"📂  Output folder: {DST.resolve()}")
    print("==========================")

if __name__ == "__main__":
    main()
