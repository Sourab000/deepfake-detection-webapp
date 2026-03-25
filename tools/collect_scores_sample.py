# tools/collect_scores_sample.py
import csv, traceback
from pathlib import Path
import sys, os
# ensure project root in path (so imports like utils.* work)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from utils.infer_mtl import DeepfakeMTLInfer
except Exception:
    print("ERROR importing utils.infer_mtl; sys.path:", sys.path[:3])
    raise

OUT = Path("tools/ffpp_score_samples.csv")
N_PER_CLASS = 40   # sample per folder

def main():
    root = Path("data/ffpp_videos_c23")
    if not root.exists():
        print("ERROR: folder data/ffpp_videos_c23 not found. Current dir:", Path.cwd())
        return

    infer = DeepfakeMTLInfer(model_path="model/best_mtl.keras",
                             method_map_path="labels/methods.json",
                             input_size=(128,128))

    rows = []
    folders = sorted([p for p in root.iterdir() if p.is_dir()])
    print("Folders found:", [f.name for f in folders])

    for fld in folders:
        files = sorted([f for f in fld.glob("*.mp4")])
        sample = files[:N_PER_CLASS]
        print(f"Scoring {len(sample)} videos from {fld.name} ...")
        for f in sample:
            try:
                r = infer.predict_video(f)
                if not r.get("ok", False):
                    print(" skip (bad):", f.name, r.get("error"))
                    continue
                rows.append([fld.name, f.name, float(r["p_fake"]), float(r["p_real"]), int(r.get("faces_used",0))])
            except Exception as e:
                print(" error scoring", f.name, type(e), e)
                traceback.print_exc()

    # write CSV
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["folder","filename","p_fake","p_real","faces_used"])
        w.writerows(rows)

    # print summary
    from collections import defaultdict
    by = defaultdict(list)
    for fld,fn,pf,pr,fu in rows:
        by[fld].append(pf)

    print("\nSummary (mean p_fake) per folder:")
    for k in sorted(by.keys()):
        arr = by[k]
        if arr:
            print(f"  {k:15s} -> mean {sum(arr)/len(arr):.4f} (n={len(arr)})")
        else:
            print(f"  {k:15s} -> no samples")
    print(f"\nWrote {OUT}")

if __name__ == "__main__":
    main()
