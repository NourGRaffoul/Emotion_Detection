"""CREMA-D index (Cao et al. 2014).

Expected layout (github.com/CheyneyComputerScience/CREMA-D, pulled with git-lfs):

    CREMA-D/
      AudioWAV/1001_DFA_ANG_XX.wav       16 kHz mono
      VideoFlash/1001_DFA_ANG_XX.flv     (or VideoMP4/*.mp4 if you converted them)
      VideoDemographics.csv              ActorID, Age, Sex, Race, Ethnicity
      processedResults/summaryTable.csv  (optional, perceived labels)

File name: ActorID_Sentence_Emotion_Intensity.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from ..labels import CREMAD_CODES

log = logging.getLogger(__name__)

FNAME_RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})$")
LFS_POINTER_MAX_BYTES = 1024  # UN-PULLED GIT-LFS POINTERS ARE TINY


def _video_lookup(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for sub in ("VideoMP4", "VideoFlash"):  # PREFER MP4
        d = root / sub
        if d.is_dir():
            for p in d.iterdir():
                if p.suffix.lower() in (".flv", ".mp4"):
                    out.setdefault(p.stem, p)
    return out


def _perceived_labels(root: Path) -> pd.Series | None:
    p = root / "processedResults" / "summaryTable.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    # VOTES ARE LETTER CODES
    vote = df.set_index("FileName")["MultiModalVote"].astype(str)
    letter = {"A": "anger", "D": "disgust", "F": "fear", "H": "happiness", "S": "sadness", "N": "neutral"}
    return vote.map(lambda v: letter.get(v.split(":")[0], None))


def build_cremad_index(root: str | Path, exclude=(), use_perceived_labels: bool = False) -> pd.DataFrame:
    root = Path(root)
    wav_dir = root / "AudioWAV"
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"{wav_dir} not found. Set paths.cremad_root in the config.")
    demo = pd.read_csv(root / "VideoDemographics.csv")
    demo = demo.rename(columns=str.strip).set_index("ActorID")
    videos = _video_lookup(root)
    perceived = _perceived_labels(root) if use_perceived_labels else None

    rows, n_lfs = [], 0
    for wav in sorted(wav_dir.glob("*.wav")):
        m = FNAME_RE.match(wav.stem)
        if m is None or wav.stem in set(exclude):
            continue
        actor, sentence, emo, intensity = m.groups()
        if wav.stat().st_size < LFS_POINTER_MAX_BYTES:
            n_lfs += 1
            continue
        label = CREMAD_CODES[emo]
        if perceived is not None:
            label = perceived.get(wav.stem) or None
            if label is None:
                continue
        vid = videos.get(wav.stem)
        a = int(actor)
        rows.append(dict(
            clip_id=wav.stem,
            actor=a,
            sentence=sentence,
            intended=CREMAD_CODES[emo],
            label=label,
            intensity=intensity,
            wav_path=str(wav),
            video_path=str(vid) if vid is not None else "",
            age=int(demo.loc[a, "Age"]),
            sex=str(demo.loc[a, "Sex"]),
            race=str(demo.loc[a, "Race"]),
        ))
    if n_lfs:
        log.warning("%d wav files look like git-lfs pointers; run `git lfs pull` in %s", n_lfs, root)
    df = pd.DataFrame(rows)
    n_novid = int((df["video_path"] == "").sum())
    if n_novid:
        log.warning("%d clips have no video file", n_novid)
    log.info("CREMA-D index: %d clips, %d actors", len(df), df["actor"].nunique())
    return df
