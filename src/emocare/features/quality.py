"""Blind signal-quality indicators q^m in [0,1]^d (higher = better).

The maps into [0,1] are fixed (not fitted), so P3's constraints (b)-(c), which bound
w_m(q) over the whole box [0,1]^d, are meaningful at test time too.

Audio (d_a = 3)
  snr_q        percentile-based SNR estimate (90th vs 10th pct. frame energy), mapped linearly
  tonality_q   1 - median spectral flatness of the louder half of frames (noise is flat)
  periodicity_q mean normalised autocorrelation peak (pitch range) of the louder half of frames
Video (d_v = 4)
  face_q       share of sampled frames with a detected face
  sharp_q      log10 variance of the Laplacian of the face crop (blur detector), mapped linearly
  exposure_q   1 - 2 |mean luminance - 0.5| of the face crop (dark / over-exposed)
  texture_q    1 - (share of textureless 8x8 blocks inside the face box) / flat_frac_zero
               (occlusion detector: a mask or hand over the face is a uniform region; the
               landmarker still "finds" the face and the occluder's edges even raise sharp_q)

Known blind spot: loud babble (other voices) has speech-like energy dynamics, so the SNR
estimate stays high. Quality weighting cannot down-weight what q cannot see.
"""
from __future__ import annotations

import numpy as np

AUDIO_Q = ("snr_q", "tonality_q", "periodicity_q")
VIDEO_Q = ("face_q", "sharp_q", "exposure_q", "texture_q")


def _lin01(v, lo, hi):
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def _frames(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    n_fr = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(n_fr)[:, None]
    return x[idx]


def audio_quality(x: np.ndarray, sr: int, snr_db_range=(0.0, 40.0), frame_ms=25, hop_ms=10) -> dict:
    n, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    fr = _frames(np.asarray(x, dtype=np.float64), n, hop)
    fr = fr - fr.mean(axis=1, keepdims=True)
    energy = np.mean(fr ** 2, axis=1) + 1e-12
    edb = 10 * np.log10(energy)
    snr_est = np.percentile(edb, 90) - np.percentile(edb, 10)

    loud = energy >= np.median(energy)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(fr[loud] * win, axis=1)) ** 2 + 1e-12
    flatness = np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)

    # FFT AUTOCORRELATION, PEAK IN 70-400 HZ
    F = np.fft.rfft(fr[loud], n=2 * n, axis=1)
    ac = np.fft.irfft(np.abs(F) ** 2, axis=1)[:, :n]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = int(sr / 400), min(int(sr / 70), n - 1)
    peak = ac[:, lo:hi].max(axis=1) if hi > lo else np.zeros(len(ac))

    return {
        "snr_q": _lin01(snr_est, *snr_db_range),
        "tonality_q": float(np.clip(1.0 - np.median(flatness), 0.0, 1.0)),
        "periodicity_q": float(np.clip(np.mean(peak), 0.0, 1.0)),
        "snr_est_db": float(snr_est),
    }


def frame_sharpness(gray: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def flat_block_fraction(gray: np.ndarray, block: int = 8, std_thresh: float = 0.5,
                        inner: float = 0.8) -> float:
    """Share of block x block tiles with std < std_thresh inside the central `inner` part of
    the crop (the crop has a 25% margin, so the centre is face, not background wall)."""
    h, w = gray.shape
    my, mx = int(h * (1 - inner) / 2), int(w * (1 - inner) / 2)
    g = gray[my:h - my, mx:w - mx].astype(np.float64)
    H, W = (g.shape[0] // block) * block, (g.shape[1] // block) * block
    if H == 0 or W == 0:
        return 0.0
    tiles = g[:H, :W].reshape(H // block, block, W // block, block).swapaxes(1, 2)
    return float(np.mean(tiles.std(axis=(2, 3)) < std_thresh))


def video_quality(crops_gray: list[np.ndarray], n_frames: int, log10_lapvar_range=(0.5, 3.0),
                  flat_block_std: float = 0.5, flat_frac_zero: float = 0.5) -> dict:
    """`crops_gray`: grayscale face crops of the frames where a face was found."""
    if n_frames == 0 or len(crops_gray) == 0:
        return {"face_q": 0.0, "sharp_q": 0.0, "exposure_q": 0.0, "texture_q": 0.0,
                "lapvar": 0.0, "flat_frac": 0.0}
    lap = np.mean([frame_sharpness(c) for c in crops_gray])
    lum = np.mean([c.mean() / 255.0 for c in crops_gray])
    flat = float(np.mean([flat_block_fraction(c, std_thresh=flat_block_std) for c in crops_gray]))
    return {
        "face_q": len(crops_gray) / n_frames,
        "sharp_q": _lin01(np.log10(lap + 1.0), *log10_lapvar_range),
        "exposure_q": float(np.clip(1.0 - 2.0 * abs(lum - 0.5), 0.0, 1.0)),
        "texture_q": float(np.clip(1.0 - flat / flat_frac_zero, 0.0, 1.0)),
        "lapvar": float(lap),
        "flat_frac": flat,
    }


def missing_quality(modality: str) -> dict:
    names = AUDIO_Q if modality == "a" else VIDEO_Q
    return {k: 0.0 for k in names}
