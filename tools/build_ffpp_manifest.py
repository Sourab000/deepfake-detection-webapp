from pathlib import Path
import csv
import pandas as pd

# ===============================
# CONFIGURATION
# ===============================
ROOT = Path("data/ffpp_faces128")   # Extracted faces
OUT  = Path("labels/ffpp_manifest.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

METHOD_MAP = {
    "original":       ("real", 0, -1),   # -1 = no manipulation type for real
    "Deepfakes":      ("fake", 1, 0),
    "FaceSwap":       ("fake", 1, 1),
    "Face2Face":      ("fake", 1, 2),
    "NeuralTextures": ("fake", 1, 3),
    "FaceShifter":    ("fake", 1, 4),
}
COMPRESSIONS = ["c23"]  # adjust later if you add raw/c40

# ===============================
# SPLIT LOGIC (train / val / test)
# ===============================
def split_for(video_id):
    h = sum(ord(c) for c in video_id) % 10
    if h < 7: return "train"   # 70%
    if h < 9: return "val"     # 20%
    return "test"              # 10%

# ===============================
# MAIN CSV BUILD
# ===============================
print("🔍 Scanning extracted faces to build manifest...")
rows = []

for method, (_, bin_lab, meth_lab) in METHOD_MAP.items():
    for comp in COMPRESSIONS:
        base = ROOT / method / comp
        if not base.exists():
            print(f"⚠️ Skipping missing folder: {base}")
            continue
        for vid_dir in base.iterdir():
            if not vid_dir.is_dir(): 
                continue
            imgs = list(vid_dir.glob("*.jpg"))
            if not imgs: 
                continue
            vid = vid_dir.name
            split = split_for(vid)
            for img in imgs:
                rows.append([str(img).replace("\\", "/"),
                             bin_lab, meth_lab, method, comp, vid, split])

# ===============================
# WRITE CSV
# ===============================
with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "binary_label", "method_label", "method_name", "compression", "video_id", "split"])
    w.writerows(rows)

# ===============================
# SUMMARY STATS
# ===============================
df = pd.read_csv(OUT)
print("\n📊 Split Distribution:")
print(df["split"].value_counts())

print("\n🎭 Method Distribution:")
print(df["method_name"].value_counts())

print(f"\n✅ Manifest built successfully!")
print(f"📝 File: {OUT.resolve()}")
print(f"🧩 Total Entries: {len(rows)}")
