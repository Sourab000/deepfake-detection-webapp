import os, glob, cv2
from pathlib import Path

print(">>> starting extractor", flush=True)

SRC = Path(r"data\ffpp_videos_c23")
DST = Path(r"data\ffpp_faces128_test")
COMP = "c23"
FRAMES_PER_VIDEO = 4
METHODS = ["original","Deepfakes","Face2Face","FaceSwap","NeuralTextures","FaceShifter"]

print("SRC exists:", SRC.exists(), SRC.resolve(), flush=True)
for m in METHODS:
    p = SRC/m
    print(f"{m:15s} exists:", p.exists(), "count:", len(list(p.glob('*.mp4'))), flush=True)

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
print("Haar loaded:", not CASCADE.empty(), flush=True)

def sample_indices(total, k):
    if total <= k: return list(range(total))
    step = total / float(k)
    return [int(i*step) for i in range(k)]

def process_one(video_path, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    print("open?", cap.isOpened(), "frames:", total, "->", video_path.name, flush=True)
    idxs = sample_indices(total, FRAMES_PER_VIDEO) if total else [0,1,2,3]
    saved = 0
    for i in idxs:
        if total: cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            print(" read fail @", i, flush=True)
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(48,48))
        if len(faces)==0:
            print(" no face @", i, flush=True)
            continue
        (x,y,w,h) = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)[0]
        cx, cy = x+w//2, y+h//2
        r = int(max(w,h)*0.7)
        x1, y1 = max(0, cx-r), max(0, cy-r)
        x2, y2 = min(frame.shape[1], cx+r), min(frame.shape[0], cy+r)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            print(" empty crop @", i, flush=True)
            continue
        crop = cv2.resize(crop, (128,128))
        cv2.imwrite(str(out_dir / f"f{i:05d}.jpg"), crop)
        saved += 1
    cap.release()
    return saved

total_saved = 0
for m in METHODS:
    videos = list((SRC/m).glob("*.mp4"))[:3]  # first 3 per method
    print(f"Processing {m}: {len(videos)} vids (testing 3)", flush=True)
    for v in videos:
        vid_id = v.stem
        out = DST / m / COMP / vid_id
        s = process_one(v, out)
        print(f"  {v.name} -> {s} crops", flush=True)
        total_saved += s

print("DONE. Total crops:", total_saved, flush=True)
print("Output root:", DST.resolve(), flush=True)
