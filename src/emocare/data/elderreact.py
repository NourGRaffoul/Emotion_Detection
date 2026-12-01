"""ElderReact index (Ma et al. 2019), used for R4 and as an external older-adult test.

!! LAYOUT ASSUMPTION - check against the README of github.com/Mayer123/ElderReact !!
We search `root` recursively for
  * annotation files whose name contains 'train', 'dev' or 'test' and ends in
    '_labels.txt' (or .csv). Each line: <clip name> <anger> <disgust> <fear>
    <happiness> <sadness> <surprise> [anything else ignored]
  * video files (*.mp4) whose stem matches the clip name.
Labels that are not already 0/1 are binarised with `elderreact.label_threshold`.
If the release differs, only `_parse_label_file` needs adapting.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
SPLIT_NAMES = {"train": "train", "dev": "cal", "val": "cal", "valid": "cal", "test": "test"}


def _split_of(name: str) -> str | None:
    low = name.lower()
    for k, v in SPLIT_NAMES.items():
        if re.search(rf"(^|[_\-.]){k}([_\-.]|$)", low):
            return v
    return None


def _parse_label_file(p: Path, emotions: list[str]) -> pd.DataFrame:
    rows = []
    for line in p.read_text().splitlines():
        tok = [t for t in re.split(r"[,\s]+", line.strip()) if t]
        if len(tok) < 1 + len(emotions):
            continue
        try:
            vals = [float(t) for t in tok[1:1 + len(emotions)]]
        except ValueError:  # HEADER
            continue
        rows.append([Path(tok[0]).stem, *vals])
    return pd.DataFrame(rows, columns=["clip_id", *emotions])


def build_elderreact_index(root: str | Path, emotions: list[str], threshold: float = 0.5) -> pd.DataFrame:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found. Set paths.elderreact_root in the config.")
    videos = {p.stem: p for p in root.rglob("*.mp4")}
    frames = []
    for p in sorted(list(root.rglob("*_labels.txt")) + list(root.rglob("*_labels.csv"))):
        split = _split_of(p.stem)
        if split is None:
            continue
        df = _parse_label_file(p, emotions)
        df["split"] = split
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no *_labels.txt annotation files under {root}")
    df = pd.concat(frames, ignore_index=True)
    vals = df[emotions].to_numpy()
    if not np.isin(vals, [0.0, 1.0]).all():
        log.info("binarising ElderReact intensities at %.2f", threshold)
        df[emotions] = (vals >= threshold).astype(int)
    else:
        df[emotions] = vals.astype(int)
    df["video_path"] = df["clip_id"].map(lambda c: str(videos.get(c, "")))
    df["wav_path"] = ""  # AUDIO DECODED FROM THE MP4
    missing = int((df["video_path"] == "").sum())
    if missing:
        log.warning("%d annotated ElderReact clips have no video file", missing)
        df = df[df["video_path"] != ""].reset_index(drop=True)
    # ALL CLEAN, BOTH MODALITIES AVAILABLE
    df["condition"], df["avail_a"], df["avail_v"] = "clean", 1, 1
    df["age_band"] = ">=50"
    log.info("ElderReact index: %d clips (%s)", len(df), df["split"].value_counts().to_dict())
    return df
