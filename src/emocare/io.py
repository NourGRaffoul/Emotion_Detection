"""Small IO helpers: tables are parquet when pyarrow is installed, else csv.gz."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df: pd.DataFrame, stem: str | Path) -> Path:
    """Save under `stem` (no suffix). Returns the written path."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if _has_pyarrow():
        p = stem.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = stem.with_suffix(".csv.gz")
        df.to_csv(p, index=False)
    return p


def load_table(stem: str | Path) -> pd.DataFrame:
    stem = Path(stem)
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv), (".csv", pd.read_csv)):
        p = stem.with_suffix(suffix)
        if p.exists():
            df = reader(p)
            if "clip_id" in df.columns:
                df["clip_id"] = df["clip_id"].astype(str)
            return df
    raise FileNotFoundError(f"no table found for {stem} (.parquet/.csv.gz/.csv)")


def table_exists(stem: str | Path) -> bool:
    stem = Path(stem)
    return any(stem.with_suffix(s).exists() for s in (".parquet", ".csv.gz", ".csv"))


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)
