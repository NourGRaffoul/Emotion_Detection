"""Label sets: K (classes), D (distress subset), binary arousal / valence maps."""
from __future__ import annotations

import numpy as np

CREMAD_CODES = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happiness",
    "SAD": "sadness",
    "NEU": "neutral",
}


def classes(cfg: dict) -> list[str]:
    return list(cfg["labels"]["classes"])


def encode(labels, class_list: list[str]) -> np.ndarray:
    lut = {c: i for i, c in enumerate(class_list)}
    return np.array([lut[l] for l in labels], dtype=int)


def distress_mask(cfg: dict) -> np.ndarray:
    """Boolean mask over K marking the distress subset D."""
    d = set(cfg["labels"]["distress"])
    cl = classes(cfg)
    unknown = d - set(cl)
    if unknown:
        raise ValueError(f"distress classes not in K: {unknown}")
    return np.array([c in d for c in cl])


def is_distress(y: np.ndarray, cfg: dict) -> np.ndarray:
    return distress_mask(cfg)[np.asarray(y)]


def binary_target(y: np.ndarray, cfg: dict, which: str) -> np.ndarray:
    """R1 binary targets. which in {'arousal', 'valence'}; 1 = high arousal / negative valence."""
    key = {"arousal": "arousal_high", "valence": "valence_negative"}[which]
    pos = set(cfg["labels"][key])
    m = np.array([c in pos for c in classes(cfg)])
    return m[np.asarray(y)].astype(int)
