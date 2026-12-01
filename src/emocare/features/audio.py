"""Audio loading and openSMILE functionals (GeMAPS / eGeMAPS / ComParE, Eyben et al. 2016)."""
from __future__ import annotations

import subprocess
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np


def load_audio(path: str | Path, sr: int = 16000) -> np.ndarray:
    """Mono float32 in [-1, 1] at `sr`. WAV via scipy; anything else via ffmpeg."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        from scipy.io import wavfile
        from scipy.signal import resample_poly
        fs, x = wavfile.read(path)
        if np.issubdtype(x.dtype, np.integer):
            x = x.astype(np.float32) / np.iinfo(x.dtype).max
        x = x.astype(np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if fs != sr:
            g = gcd(int(fs), int(sr))
            x = resample_poly(x, sr // g, int(fs) // g).astype(np.float32)
        return x
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


@lru_cache(maxsize=None)
def _smile(feature_set: str):
    import opensmile
    return opensmile.Smile(
        feature_set=getattr(opensmile.FeatureSet, feature_set),
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def feature_names(feature_set: str) -> list[str]:
    return list(_smile(feature_set).feature_names)


def functionals(x: np.ndarray, sr: int, feature_set: str = "eGeMAPSv02") -> np.ndarray:
    """One functional vector per clip (88 for eGeMAPSv02, 62 for GeMAPSv01b, 6373 for ComParE_2016)."""
    smile = _smile(feature_set)
    if len(x) < int(0.1 * sr):
        return np.full(len(smile.feature_names), np.nan, dtype=np.float32)
    df = smile.process_signal(x, sr)
    return df.to_numpy(dtype=np.float32).ravel()
