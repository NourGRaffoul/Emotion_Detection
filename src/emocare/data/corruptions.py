"""Acquisition corruptions applied to raw signals before feature extraction.

All functions are deterministic given the per-clip `corr_seed` stored in the index,
so the convex and deep pipelines see exactly the same corrupted inputs.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


# AUDIO
def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.arange(len(spec), dtype=float)
    f[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(f), n=n)


def _babble(n: int, sources: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(n)
    for s in sources:
        if len(s) == 0:
            continue
        s = np.tile(s, int(np.ceil(n / len(s))))[:n]
        out += s / (np.std(s) + 1e-12)
    return out


def make_noise(kind: str, n: int, rng: np.random.Generator, babble_sources=None) -> np.ndarray:
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "pink":
        return _pink(n, rng)
    if kind == "babble":
        if not babble_sources:
            return _pink(n, rng)  # FALLBACK
        return _babble(n, babble_sources)
    raise ValueError(f"unknown noise type {kind}")


def mix_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so that 10 log10(P_x / P_noise) = snr_db and add it."""
    px = np.mean(x ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    y = x + noise * np.sqrt(px / (pn * 10 ** (snr_db / 10)))
    peak = np.max(np.abs(y))
    return (y / peak * 0.99 if peak > 1.0 else y).astype(np.float32)


def corrupt_audio(x: np.ndarray, row, load_babble: Callable[[str], np.ndarray] | None = None) -> np.ndarray:
    """Apply the clip's assigned audio condition. Returns x unchanged unless audio_noisy."""
    if row["condition"] != "audio_noisy":
        return x
    rng = np.random.default_rng(int(row["corr_seed"]))
    sources = None
    ids = row.get("babble_ids")
    if row["a_noise"] == "babble" and load_babble is not None and isinstance(ids, str) and ids:
        sources = [load_babble(cid) for cid in ids.split(";") if cid]
    noise = make_noise(row["a_noise"], len(x), rng, sources)
    return mix_at_snr(x, noise, float(row["a_snr_db"]))


# VIDEO
def blur(frame: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(frame, (0, 0), sigmaX=float(sigma))


def darken(frame: np.ndarray, gamma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    f = (frame.astype(np.float32) / 255.0) ** float(gamma)
    if rng is not None:  # LOW-LIGHT NOISE
        f = f + rng.normal(0, 0.02, size=f.shape)
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def occlude(frame: np.ndarray, frac: float, face_box=None) -> np.ndarray:
    """Black out the bottom `frac` of the face box (mask-like); centre region if no box."""
    out = frame.copy()
    h, w = frame.shape[:2]
    if face_box is None:
        x0, y0, x1, y1 = int(0.3 * w), int(0.2 * h), int(0.7 * w), int(0.8 * h)
    else:
        x0, y0, x1, y1 = (int(v) for v in face_box)
    y_cut = int(y1 - frac * (y1 - y0))
    out[max(y_cut, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 0
    return out


def corrupt_video(frames: list[np.ndarray], row, face_boxes=None) -> list[np.ndarray]:
    """Apply the clip's assigned video condition. `face_boxes` (from the clean pass) is
    used to place occlusions on the face; a missing box falls back to the frame centre."""
    if row["condition"] != "video_degraded":
        return frames
    rng = np.random.default_rng(int(row["corr_seed"]) + 7)
    kind, sev = row["v_kind"], float(row["v_severity"])
    out = []
    last_box = None
    for t, f in enumerate(frames):
        if kind == "blur":
            out.append(blur(f, sev))
        elif kind == "dark":
            out.append(darken(f, sev, rng))
        elif kind == "occlusion":
            box = face_boxes[t] if face_boxes is not None and t < len(face_boxes) else None
            last_box = box if box is not None else last_box
            out.append(occlude(f, sev, last_box))
        else:
            raise ValueError(f"unknown video corruption {kind}")
    return out
