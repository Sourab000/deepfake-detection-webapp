import cv2
import numpy as np

# Keep aligned with training
IMG_SIZE = 128
MAX_FRAMES = 50

def _to_rgb(frame):
    """Ensure frame is RGB; handle grayscale/BGR safely."""
    if frame is None:
        return None
    try:
        # If grayscale
        if len(frame.shape) == 2 or frame.shape[2] == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            return frame
        # Assume BGR from OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame
    except Exception:
        return frame

def preprocess_frames(frames, target_size=(IMG_SIZE, IMG_SIZE), max_frames=MAX_FRAMES, normalize=True):
    """
    Preprocess frames into shape (max_frames, H, W, 3).
    - Convert to RGB
    - Resize to target_size
    - Truncate or pad
    - Normalize [0,1] if normalize=True
    """
    processed = []

    # Collect up to max_frames
    for fr in frames:
        if fr is None:
            continue
        try:
            fr = _to_rgb(fr)
            if fr is None:
                continue
            resized = cv2.resize(fr, target_size)  # (H, W, 3)
            processed.append(resized)
            if len(processed) >= max_frames:
                break
        except Exception as e:
            print(f"[WARNING] Skipped a bad frame: {e}")
            continue

    if len(processed) == 0:
        print("[ERROR] preprocess_frames: No valid frames after processing.")
        return np.zeros((max_frames, target_size[1], target_size[0], 3), dtype=np.float32)

    arr = np.array(processed, dtype=np.float32)

    # Normalize
    if normalize:
        arr = arr / 255.0

    # Pad if fewer than max_frames
    if arr.shape[0] < max_frames:
        pad_len = max_frames - arr.shape[0]
        h, w = target_size
        pad = np.zeros((pad_len, h, w, 3), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)

    # Ensure exactly max_frames
    if arr.shape[0] > max_frames:
        arr = arr[:max_frames]

    return arr
