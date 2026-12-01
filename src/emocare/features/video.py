"""Frame sampling, face analysis (MediaPipe FaceLandmarker) and visual functionals.

Vision feature vector phi^v (d_v = 104): mean and std over the sampled frames of the 52
MediaPipe blendshape scores (action-unit-like activations, cf. OpenFace AUs in ElderReact).
Frames without a detected face are excluded; a clip with no face at all is treated as a
missing visual modality (a^v = 0).

Model file: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

N_BLENDSHAPES = 52
VIDEO_FEATURE_NAMES = [f"bs{j:02d}_mean" for j in range(N_BLENDSHAPES)] + \
                      [f"bs{j:02d}_std" for j in range(N_BLENDSHAPES)]


# DECODING
def _read_all_cv2(path: str) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _read_all_ffmpeg(path: str) -> list[np.ndarray]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0:s=x", path], check=True, capture_output=True, text=True).stdout.strip()
    w, h = (int(v) for v in probe.split("x")[:2])
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = arr.size // (w * h * 3)
    return list(arr[: n * w * h * 3].reshape(n, h, w, 3))


def read_frames(path: str | Path, n_frames: int) -> list[np.ndarray]:
    """`n_frames` uniformly spaced RGB frames (fewer if the video is shorter)."""
    path = str(path)
    frames = _read_all_cv2(path)
    if not frames:
        frames = _read_all_ffmpeg(path)
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, num=min(n_frames, len(frames))).round().astype(int)
    return [frames[i] for i in idx]


# FACE ANALYSIS
class FaceAnalyzer:
    """Thin wrapper around MediaPipe's FaceLandmarker (IMAGE mode, one face, blendshapes)."""

    def __init__(self, model_path: str | Path, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing; see the URL in emocare/features/video.py")
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            output_face_blendshapes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def analyze(self, frame_rgb: np.ndarray):
        """Returns (found, bbox (x0,y0,x1,y1) in pixels or None, blendshapes (52,) or None)."""
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        res = self._lm.detect(img)
        if not res.face_landmarks:
            return False, None, None
        h, w = frame_rgb.shape[:2]
        xs = np.array([p.x for p in res.face_landmarks[0]]) * w
        ys = np.array([p.y for p in res.face_landmarks[0]]) * h
        bbox = (xs.min(), ys.min(), xs.max(), ys.max())
        bs = None
        if res.face_blendshapes:
            bs = np.array([c.score for c in res.face_blendshapes[0]], dtype=np.float32)
        return True, bbox, bs

    def close(self):
        self._lm.close()


def crop_face(frame: np.ndarray, bbox, size: int, margin: float = 0.25) -> np.ndarray:
    """Square crop around `bbox` enlarged by `margin`, resized to size x size (RGB uint8)."""
    import cv2
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (1 + margin) / 2
    xa, xb = int(max(cx - half, 0)), int(min(cx + half, w))
    ya, yb = int(max(cy - half, 0)), int(min(cy + half, h))
    crop = frame[ya:yb, xa:xb]
    if crop.size == 0:
        crop = frame
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def blendshape_functionals(bs: list[np.ndarray]) -> np.ndarray:
    if not bs:
        return np.full(2 * N_BLENDSHAPES, np.nan, dtype=np.float32)
    m = np.stack(bs)
    return np.concatenate([m.mean(axis=0), m.std(axis=0)]).astype(np.float32)
