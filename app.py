# app.py
import os, zipfile, cv2
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from utils.infer_mtl import DeepfakeMTLInfer

# ==============================
# Config
# ==============================
app = Flask(__name__)
app.secret_key = "supersecretkey"

app.config["UPLOAD_FOLDER"] = "uploads"
app.config["BATCH_FOLDER"] = "batch_uploads"
app.config["STATIC_THUMBS"] = "static/thumbnails"

Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
Path(app.config["BATCH_FOLDER"]).mkdir(parents=True, exist_ok=True)
Path(app.config["STATIC_THUMBS"]).mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------
# 3–zone decision on calibrated p_fake:
# p_fake <  LOW_TH        -> Real
# LOW_TH <= p_fake < HIGH_TH -> Suspicious
# p_fake >= HIGH_TH       -> Fake
#
# Tuned from your score statistics so that:
# - Originals (~0.75) fall mostly in Suspicious, not Fake
# - Strong fakes (~0.88–0.91) fall in Fake
# ----------------------------------------------------
LOW_TH = 0.78
HIGH_TH = 0.90

# ==============================
# Load MTL Model
# ==============================
infer = DeepfakeMTLInfer(
    model_path="model/best_mtl.keras",
    method_map_path="labels/methods.json",
    input_size=(128, 128),
)

# ==============================
# Thumbnail helper
# ==============================
def generate_thumbnail(video_path, thumb_path):
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    if ret:
        thumb = cv2.resize(frame, (160, 90))
        cv2.imwrite(str(thumb_path), thumb)
    cap.release()


def classify_from_pfake(p_fake: float) -> str:
    """Map calibrated p_fake -> 'Real' / 'Suspicious' / 'Fake'."""
    if p_fake >= HIGH_TH:
        return "Fake"
    elif p_fake >= LOW_TH:
        return "Suspicious"
    else:
        return "Real"


# ==============================
# Routes
# ==============================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Single video analysis"""
    f = request.files.get("file")
    if not f or f.filename == "":
        flash("No video file uploaded.")
        return redirect(url_for("index"))

    save_path = Path(app.config["UPLOAD_FOLDER"]) / f.filename
    f.save(str(save_path))

    res = infer.predict_video(save_path)
    generate_thumbnail(save_path, Path(app.config["STATIC_THUMBS"]) / f"{f.filename}.jpg")

    if not res["ok"]:
        flash(res["error"])
        return redirect(url_for("index"))

    # calibrated probabilities from infer_mtl (after temperature scaling)
    p_fake = float(res["p_fake"])
    p_real = float(res["p_real"])

    label = classify_from_pfake(p_fake)

    # Only for Fake we show bars + manipulation type
    show_bars = (label == "Fake")
    confidence_real = p_real if show_bars else None
    confidence_fake = p_fake if show_bars else None
    method_top3 = res["method_top3"] if show_bars else []

    return render_template(
        "result.html",
        mode="single",
        filename=f.filename,
        label=label,                    # "Real" / "Suspicious" / "Fake"
        faces_used=res.get("faces_used", 0),

        # for the small calibration summary (only used when label == 'Fake')
        raw_p_real=p_real,
        raw_p_fake=p_fake,
        low_th=LOW_TH,
        high_th=HIGH_TH,

        # UI bars (Fake only)
        confidence_real=confidence_real,
        confidence_fake=confidence_fake,
        method_top3=method_top3,
    )


@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    """Batch ZIP of videos"""
    batch_file = request.files.get("batch_file")
    if not batch_file or batch_file.filename == "":
        flash("No ZIP file uploaded.")
        return redirect(url_for("index"))

    save_path = Path(app.config["BATCH_FOLDER"]) / batch_file.filename
    batch_file.save(str(save_path))

    extract_dir = Path(app.config["BATCH_FOLDER"]) / batch_file.filename.replace(".zip", "")
    if extract_dir.exists():
        import shutil
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(exist_ok=True)

    try:
        with zipfile.ZipFile(save_path, "r") as zf:
            zf.extractall(extract_dir)
    except Exception as e:
        flash(f"Could not extract ZIP: {e}")
        return redirect(url_for("index"))

    results = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        for vid in extract_dir.rglob(ext):
            res = infer.predict_video(vid)
            generate_thumbnail(vid, Path(app.config["STATIC_THUMBS"]) / f"{vid.name}.jpg")
            if res["ok"]:
                p_fake = float(res["p_fake"])
                label = classify_from_pfake(p_fake)
                results.append(
                    {
                        "filename": vid.name,
                        "label": label,
                        # store p_fake as "manipulation score"
                        "confidence": p_fake,
                        "gt_root": vid.parent.name,
                    }
                )

    if not results:
        flash("No valid videos found in ZIP.")
        return redirect(url_for("index"))

    # Metrics: treat Suspicious as Fake (or adjust if you want)
    try:
        from sklearn.metrics import classification_report

        y_true, y_pred = [], []
        for r in results:
            gt = "Real" if "real" in r.get("gt_root", "").lower() else "Fake"
            pred = r["label"]
            if pred == "Suspicious":
                pred = "Fake"
            y_true.append(gt)
            y_pred.append(pred)

        rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        report = {
            "accuracy": rep.get("accuracy", 0.0),
            "Real": {
                "precision": rep.get("Real", {}).get("precision", 0.0),
                "recall": rep.get("Real", {}).get("recall", 0.0),
            },
            "Fake": {
                "precision": rep.get("Fake", {}).get("precision", 0.0),
                "recall": rep.get("Fake", {}).get("recall", 0.0),
            },
        }
    except Exception:
        report = {
            "accuracy": 0.0,
            "Real": {"precision": 0.0, "recall": 0.0},
            "Fake": {"precision": 0.0, "recall": 0.0},
        }

    return render_template("result.html", mode="batch", results=results, report=report)


# ========== JSON API ==========
@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("file")
    if not f or f.filename == "":
        return jsonify({"ok": False, "error": "no file"}), 400

    save_path = Path(app.config["UPLOAD_FOLDER"]) / f.filename
    f.save(str(save_path))

    res = infer.predict_video(save_path)
    if not res["ok"]:
        return jsonify(res), 200

    p_fake = float(res["p_fake"])
    res_out = dict(res)
    res_out["p_fake"] = p_fake
    res_out["p_real"] = float(res["p_real"])
    res_out["label"] = classify_from_pfake(p_fake)
    res_out["low_th"] = LOW_TH
    res_out["high_th"] = HIGH_TH
    return jsonify(res_out), 200


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
