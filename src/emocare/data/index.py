"""Read/write the clip index (one human-readable CSV per dataset under paths.interim)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import path as cfg_path

STRING_COLS = ("clip_id", "wav_path", "video_path", "a_noise", "v_kind", "babble_ids",
               "condition", "split", "age_band", "label", "sex")


def index_path(cfg: dict, name: str = "cremad") -> Path:
    return cfg_path(cfg, "interim") / f"{name}_index.csv"


def save_index(df: pd.DataFrame, cfg: dict, name: str = "cremad") -> Path:
    p = index_path(cfg, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


def load_index(cfg: dict, name: str = "cremad") -> pd.DataFrame:
    df = pd.read_csv(index_path(cfg, name), dtype={"clip_id": str})
    for c in STRING_COLS:  # CSV TURNS "" INTO NAN
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    return df
