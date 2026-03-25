# utils/infer_mtl.py
import json
from pathlib import Path
from typing import Dict, Tuple, List, Any

import cv2
import numpy as np
import tensorflow as tf

HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

DEFAULT_METHOD_MAP: Dict[int, str] = {
    0: "Deepfakes",
    1: "FaceSwap",
    2: "Face2Face",
    3: "NeuralTextures",
    4: "FaceShifter",
}


def _lap_var(img_bgr: np.ndarray) -> float:
    """Variance of Laplacian as a simple sharpness score."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class DeepfakeMTLInfer:
    def __init__(
        self,
        model_path: str = "model/best_mtl.keras",
        method_map_path: str = "labels/methods.json",
        input_size: Tuple[int, int] = (128, 128),
    ):
        # ---------- model ----------
        self.model = tf.keras.models.load_model(model_path)
        self.input_size = input_size

        # ---------- face detector ----------
        self.face_det = cv2.CascadeClassifier(HAAR_PATH)
        if self.face_det.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {HAAR_PATH}")

        # ---------- method classes ----------
        self.method_map = self._load_method_map(method_map_path)

        # ---------- calibration ----------
        self.T = 1.0  # temperature
        calib_path = Path("model/calibration.npz")
        if calib_path.exists():
            try:
                data = np.load(calib_path)
                self.T = float(data.get("T", 1.0))
                print(f"[CALIB] Loaded temperature T={self.T:.3f}")
            except Exception as e:
                print(f"[CALIB] Could not load calibration: {e}")
                self.T = 1.0

    # -------- calibration helper --------
    def _calibrate_probs(self, p_raw: np.ndarray) -> np.ndarray:
        """
        Apply temperature scaling T learned from validation.
        p_raw: 1D array of raw p_fake probabilities.
        """
        p = np.clip(np.asarray(p_raw, dtype=np.float32), 1e-6, 1.0 - 1e-6)
        if abs(self.T - 1.0) < 1e-6:
            return p
        logit = np.log(p / (1.0 - p))
        logit_T = logit / self.T
        return 1.0 / (1.0 + np.exp(-logit_T))

    # -------- misc helpers --------
    def _load_method_map(self, path: str) -> Dict[int, str]:
        p = Path(path)
        try:
            if p.exists():
                raw = p.read_text(encoding="utf-8").strip()
                if raw:
                    data = json.loads(raw)
                    mm = {int(k): str(v) for k, v in data.items()}
                    if set(mm.keys()) == set(DEFAULT_METHOD_MAP.keys()):
                        return mm
                    print(f"[WARN] {p} keys mismatch, using default method map.")
                else:
                    print(f"[WARN] {p} empty, using default method map.")
            else:
                print(f"[WARN] {p} not found, using default method map.")
        except Exception as e:
            print(f"[WARN] Could not parse {p}: {e}. Using default method map.")
        return DEFAULT_METHOD_MAP.copy()

    def _preproc(self, face_bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.input_size, interpolation=cv2.INTER_AREA)
        return img.astype(np.float32) / 255.0

    def _detect_faces(self, frame_bgr: np.ndarray) -> List[np.ndarray]:
        H, W = frame_bgr.shape[:2]
        min_side = max(48, int(0.15 * H))  # ≈15% of frame height
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_det.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(min_side, min_side),
        )
        crops: List[np.ndarray] = []
        for (x, y, w, h) in faces:
            pad = int(0.15 * max(w, h))
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(W, x + w + pad)
            y1 = min(H, y + h + pad)
            crop = frame_bgr[y0:y1, x0:x1]

            if (
                crop.size
                and crop.shape[0] >= 40
                and crop.shape[1] >= 40
                and _lap_var(crop) > 25.0
            ):
                crops.append(crop)
        return crops

    # -------- main API --------
    def predict_video(
        self,
        video_path: Path | str,
        sample_every: int = 8,
        max_frames: int = 160,
    ) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"ok": False, "error": "Could not open video."}

        frame_idx = 0
        sampled = 0
        frame_scores: List[float] = []
        method_collect: List[np.ndarray] = []

        while sampled < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                faces = self._detect_faces(frame)
                if faces:
                    X = np.stack([self._preproc(f) for f in faces], axis=0)
                    preds_bin, method_probs = self.model.predict(X, verbose=0)

                    # ------- apply calibration here -------
                    p_fake_faces_raw = preds_bin.reshape(-1)
                    p_fake_faces = self._calibrate_probs(p_fake_faces_raw)

                    # frame-level score = max fake prob among faces
                    frame_scores.append(
                        float(np.clip(p_fake_faces.max(), 0.0, 1.0))
                    )
                    method_collect.append(method_probs.mean(axis=0))

                sampled += 1

            frame_idx += 1

        cap.release()

        if not frame_scores:
            return {"ok": False, "error": "No reliable faces detected."}

        scores = np.array(frame_scores, dtype=float)
        # trimmed mean: ignore extreme 20% tail on each side
        if scores.size >= 5:
            lo, hi = np.quantile(scores, [0.2, 0.8])
            scores = scores[(scores >= lo) & (scores <= hi)]

        p_fake = float(np.clip(scores.mean(), 0.0, 1.0))
        p_real = float(1.0 - p_fake)

        # method aggregation
        M = np.mean(np.stack(method_collect, 0), axis=0).astype(float)
        M = np.clip(M, 0.0, 1.0)
        top_k = np.argsort(M)[::-1][:3]
        method_top = [(self.method_map[int(i)], float(M[i])) for i in top_k]

        return {
            "ok": True,
            "faces_used": int(len(frame_scores)),
            "p_real": p_real,
            "p_fake": p_fake,
            "method_distribution": {
                self.method_map[int(i)]: float(M[i])
                for i in range(M.shape[0])
            },
            "method_top3": method_top,
        }
