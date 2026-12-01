"""Speaker-independent splits, age bands, simulated acquisition conditions, groups G."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CONDITIONS = ("clean", "audio_noisy", "video_degraded", "audio_missing", "video_missing")


# AGE BANDS
def age_band_labels(edges: list[int]) -> list[str]:
    labels = [f"<{edges[0]}"]
    labels += [f"{lo}-{hi - 1}" for lo, hi in zip(edges[:-1], edges[1:])]
    labels.append(f">={edges[-1]}")
    return labels


def age_band(ages, edges: list[int]) -> np.ndarray:
    labels = age_band_labels(edges)
    idx = np.searchsorted(np.asarray(edges), np.asarray(ages), side="right")
    return np.array(labels, dtype=object)[idx]


# ACTOR SPLITS
def _largest_remainder(n: int, fractions: dict[str, float]) -> dict[str, int]:
    names = list(fractions)
    raw = np.array([fractions[k] for k in names], dtype=float)
    raw = raw / raw.sum() * n
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: n - base.sum()]:
        base[i] += 1
    return dict(zip(names, base))


def split_actors(actors: pd.DataFrame, fractions: dict[str, float], strata: list[str], seed: int) -> dict:
    """Assign each actor to a split, stratified by `strata` columns of `actors`.

    `actors` has one row per actor with column 'actor' and the strata columns.
    """
    rng = np.random.default_rng(seed)
    assign = {}
    for _, grp in actors.groupby(strata, sort=True):
        ids = grp["actor"].to_numpy().copy()
        rng.shuffle(ids)
        counts = _largest_remainder(len(ids), fractions)
        start = 0
        for split, c in counts.items():
            for a in ids[start:start + c]:
                assign[a] = split
            start += c
    return assign


def add_splits(index: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sc = cfg["splits"]
    df = index.copy()
    df["age_band"] = age_band(df["age"], sc["age_band_edges"])
    actors = df.groupby("actor").first().reset_index()[["actor", *sc["stratify_by"]]]
    assign = split_actors(actors, sc["fractions"], sc["stratify_by"], cfg["seed"])
    df["split"] = df["actor"].map(assign)
    tab = df.groupby(["split", "age_band"])["actor"].nunique().unstack(fill_value=0)
    log.info("actors per split x age band:\n%s", tab)
    if (tab == 0).any().any():
        log.warning("some split has no actor in some age band; consider other fractions/seed")
    return df


def outer_folds(index: pd.DataFrame, cfg: dict, n_folds: int = 5) -> pd.DataFrame:
    """Outer actor-level CV: every actor is in the test fold exactly once. Within each stratum
    (age band x sex) actors are dealt round-robin to folds; for fold k the remaining actors are
    split into train / cal with the same proportions as `splits.fractions`.
    Returns one row per (fold, actor) with columns fold, actor, role in {train, cal, test}."""
    sc = cfg["splits"]
    rng = np.random.default_rng(cfg["seed"] + 100)
    df = index.copy()
    if "age_band" not in df:
        df["age_band"] = age_band(df["age"], sc["age_band_edges"])
    actors = df.groupby("actor").first().reset_index()[["actor", *sc["stratify_by"]]]
    fold_of, offset = {}, 0
    for _, grp in actors.groupby(sc["stratify_by"], sort=True):
        ids = grp["actor"].to_numpy().copy()
        rng.shuffle(ids)
        for j, a in enumerate(ids):
            fold_of[a] = (j + offset) % n_folds
        offset += len(ids)  # BALANCES FOLD SIZES ACROSS STRATA
    fr = sc["fractions"]
    inner = {"train": fr["train"], "cal": fr["cal"]}
    rows = []
    for k in range(n_folds):
        rest = actors[actors["actor"].map(fold_of) != k]
        assign = split_actors(rest, inner, sc["stratify_by"], cfg["seed"] + 1000 + k)
        for a in actors["actor"]:
            rows.append({"fold": k, "actor": a, "role": "test" if fold_of[a] == k else assign[a]})
    return pd.DataFrame(rows)


# CONDITIONS
def assign_conditions(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Draw one acquisition condition (and its severity) per clip, deterministically.

    Adds: condition, avail_a, avail_v, a_noise, a_snr_db, v_kind, v_severity,
    corr_seed, babble_ids. Babble talkers come from *other actors of the same split*.
    """
    cc = cfg["conditions"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    out = df.copy().reset_index(drop=True)
    names = list(cc["probs"])
    unknown = set(names) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions {unknown}; allowed {CONDITIONS}")
    p = np.array([cc["probs"][k] for k in names], dtype=float)
    out["condition"] = rng.choice(names, size=len(out), p=p / p.sum())
    out["avail_a"] = (out["condition"] != "audio_missing").astype(int)
    out["avail_v"] = (out["condition"] != "video_missing").astype(int)
    if "video_path" in out:
        out.loc[out["video_path"].fillna("") == "", "avail_v"] = 0

    n = len(out)
    lo, hi = cc["audio"]["snr_db"]
    out["a_noise"] = rng.choice(cc["audio"]["noise_types"], size=n)
    out["a_snr_db"] = rng.uniform(lo, hi, size=n)
    out["v_kind"] = rng.choice(cc["video"]["kinds"], size=n)
    sev_ranges = {"blur": cc["video"]["blur_sigma"], "occlusion": cc["video"]["occlusion_frac"],
                  "dark": cc["video"]["dark_gamma"]}
    u = rng.uniform(size=n)
    out["v_severity"] = [sev_ranges[k][0] + ui * (sev_ranges[k][1] - sev_ranges[k][0])
                         for k, ui in zip(out["v_kind"], u)]
    out["corr_seed"] = rng.integers(0, 2**31 - 1, size=n)

    # BABBLE SOURCES: OTHER ACTORS, SAME SPLIT
    n_talk = int(cc["audio"]["babble_talkers"])
    babble = [""] * n
    by_split = {s: g for s, g in out.groupby("split")} if "split" in out else {None: out}
    for i in np.flatnonzero((out["condition"] == "audio_noisy") & (out["a_noise"] == "babble")):
        pool = by_split[out.at[i, "split"] if "split" in out else None]
        pool = pool[pool["actor"] != out.at[i, "actor"]]["clip_id"].to_numpy()
        babble[i] = ";".join(rng.choice(pool, size=min(n_talk, len(pool)), replace=False))
    out["babble_ids"] = babble

    # BLANK FIELDS UNUSED BY THE CONDITION
    out.loc[out["condition"] != "audio_noisy", ["a_noise"]] = ""
    out.loc[out["condition"] != "audio_noisy", ["a_snr_db"]] = np.nan
    out.loc[out["condition"] != "video_degraded", ["v_kind"]] = ""
    out.loc[out["condition"] != "video_degraded", ["v_severity"]] = np.nan
    return out


def make_groups(df: pd.DataFrame, by: list[str]) -> np.ndarray:
    """Group label per clip, e.g. '>=50|audio_noisy'."""
    return df[by].astype(str).agg("|".join, axis=1).to_numpy()
