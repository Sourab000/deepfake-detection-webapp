# tools/debug_infer_single.py
import sys
from pathlib import Path
# tools/debug_infer_single.py
import sys
from pathlib import Path

# ensure project root (one level above tools/) is on sys.path so "import utils" works
ROOT = Path(__file__).resolve().parents[1]   # project root
sys.path.insert(0, str(ROOT))

from utils.infer_mtl import DeepfakeMTLInfer
import numpy as np
import cv2
# ... rest of script unchanged ...

from utils.infer_mtl import DeepfakeMTLInfer
import numpy as np
import cv2

MODEL = "model/best_mtl.keras"
METHOD_MAP = "labels/methods.json"
OUT_DIR = Path("tools/debug_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def dump_crops(crops, prefix):
    for i, c in enumerate(crops[:8]):
        p = OUT_DIR / f"{prefix}_crop_{i}.jpg"
        cv2.imwrite(str(p), c)
    return [str(p) for p in (OUT_DIR.glob(f"{prefix}_crop_*"))]

def main(video_path):
    inf = DeepfakeMTLInfer(model_path=MODEL, method_map_path=METHOD_MAP)
    # smaller sample_every to collect more frames if needed
    res = inf.predict_video(video_path, sample_every=4, max_frames=120)
    print("RESULT:", res)

    # We'll also run a per-frame debug run to get internal frame_scores & crops:
    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    sampled = 0
    debug_scores = []
    debug_crops_idx = []
    while sampled < 120:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % 4 == 0:
            faces = inf._detect_faces(frame)
            if faces:
                X = np.stack([inf._preproc(f) for f in faces], axis=0)
                bin_logits, method_probs = inf.model.predict(X, verbose=0)
                p_fake_faces = bin_logits.reshape(-1)
                frame_score = float(np.clip(p_fake_faces.mean(), 0.0, 1.0))
                debug_scores.append(frame_score)
                # save one crop per frame to inspect visually
                crop_list = faces
                if crop_list:
                    fname_prefix = f"frame{frame_idx}"
                    dump_crops(crop_list, fname_prefix)
                    debug_crops_idx.append((frame_idx, len(crop_list)))
            sampled += 1
        frame_idx += 1
    cap.release()

    print("Per-frame scores (first 40):", debug_scores[:40])
    print("Saved example crops in:", OUT_DIR.resolve())
    print("Frames with faces and count:", debug_crops_idx[:20])
    print("Median p_fake:", np.median(debug_scores))
    print("Mean p_fake:", np.mean(debug_scores))
    print("Trimmed mean (20-80):")
    arr = np.array(debug_scores)
    if arr.size>=5:
        lo, hi = np.quantile(arr, [0.2,0.8])
        trimmed = arr[(arr>=lo)&(arr<=hi)]
        print(trimmed.mean(), "count", trimmed.size)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/debug_infer_single.py path/to/video.mp4")
    else:
        main(sys.argv[1])
