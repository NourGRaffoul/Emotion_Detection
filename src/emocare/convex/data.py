"""Assemble per-split arrays (features, availability a^m, quality q^m, labels, groups)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import MODALITIES
from ..config import path as cfg_path
from ..data.index import load_index
from ..data.splits import make_groups
from ..features.quality import AUDIO_Q, VIDEO_Q
from ..io import load_table
from ..labels import classes, encode

log = logging.getLogger(__name__)

QUALITY_COLS = {"a": list(AUDIO_Q), "v": list(VIDEO_Q)}


@dataclass
class ModalityData:
    X: np.ndarray  # (N, D), NAN WHERE UNAVAILABLE
    avail: np.ndarray  # (N,)
    Q: np.ndarray  # (N, Q) IN [0, 1]

    def subset(self, m):
        return ModalityData(self.X[m], self.avail[m], self.Q[m])


@dataclass
class SplitData:
    clip_ids: np.ndarray
    y: np.ndarray
    groups: np.ndarray  # GROUPS FOR THE ROBUST TERMS
    actors: np.ndarray
    meta: pd.DataFrame
    mods: dict = field(default_factory=dict)
    eval_groups: np.ndarray | None = None  # AGE BAND|CONDITION, FOR REPORTING

    @property
    def N(self) -> int:
        return len(self.y)

    def subset(self, mask) -> "SplitData":
        mask = np.asarray(mask)
        return SplitData(self.clip_ids[mask], self.y[mask], self.groups[mask], self.actors[mask],
                         self.meta[mask].reset_index(drop=True),
                         {m: d.subset(mask) for m, d in self.mods.items()},
                         None if self.eval_groups is None else self.eval_groups[mask])


def load_features(cfg: dict, variant: str, prefix: str = "") -> dict[str, pd.DataFrame]:
    """Feature tables of the P1 inputs. features.p1_audio_set picks audio_<set>_<variant>
    (eGeMAPSv02, or wavlm from scripts/16); the optional features.p1_video_set picks
    video_<set>_<variant> (e.g. resnet from scripts/16) instead of the blendshapes video_<variant>.
    p1_video_set is deliberately absent from default.yaml so existing P1 caches stay valid."""
    fdir = cfg_path(cfg, "features")
    vset = cfg["features"].get("p1_video_set") or ""
    return {
        "a": load_table(fdir / f"{prefix}audio_{cfg['features']['p1_audio_set']}_{variant}"),
        "v": load_table(fdir / (f"{prefix}video_{vset}_{variant}" if vset else f"{prefix}video_{variant}")),
        "q": load_table(fdir / f"{prefix}quality_{variant}"),
    }


def assemble(index: pd.DataFrame, feats: dict[str, pd.DataFrame], cfg: dict,
             variant: str = "cond", label_col: str = "label") -> SplitData:
    df = index.merge(feats["q"], on="clip_id", how="inner", suffixes=("", "_q"))
    if "error" in df:  # DROP FAILED EXTRACTIONS
        failed = df["error"].fillna("").astype(str) != ""
        if failed.any():
            log.warning("dropping %d clips with extraction errors: %s", int(failed.sum()),
                        ", ".join(df.loc[failed, "clip_id"].head(10)))
            df = df[~failed].reset_index(drop=True)
    # AVAILABILITY FROM THE QUALITY TABLE, INCLUDING SIMULATED MISSING
    for m in MODALITIES:
        col = f"avail_{m}"
        df[col] = df[f"{col}_q"] if f"{col}_q" in df else df[col]
    if variant == "clean":
        df["condition"] = "clean"
    mods = {}
    for m in MODALITIES:
        F = feats[m].set_index("clip_id").reindex(df["clip_id"])
        X = F.to_numpy(dtype=np.float64)
        avail = df[f"avail_{m}"].to_numpy().astype(bool) & ~np.isnan(X).any(axis=1)
        X[~avail] = np.nan
        Q = df[QUALITY_COLS[m]].to_numpy(dtype=np.float64)
        Q[~avail] = 0.0
        mods[m] = ModalityData(X, avail, np.clip(Q, 0.0, 1.0))
    y = encode(df[label_col], classes(cfg)) if label_col in df else np.full(len(df), -1)
    return SplitData(
        clip_ids=df["clip_id"].to_numpy(),
        y=y,
        groups=make_groups(df, cfg["conditions"]["groups_by"]),
        eval_groups=make_groups(df, ["age_band", "condition"]),
        actors=df["actor"].to_numpy() if "actor" in df else np.zeros(len(df), int),
        meta=df,
        mods=mods,
    )


def load_splits(cfg: dict, variant: str = "cond", splits=("train", "cal", "test")) -> dict[str, SplitData]:
    index = load_index(cfg)
    feats = load_features(cfg, variant)
    return {s: assemble(index[index["split"] == s].reset_index(drop=True), feats, cfg, variant)
            for s in splits}
