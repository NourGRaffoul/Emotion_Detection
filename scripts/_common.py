"""Shared setup for the experiment scripts (config, logging, result folders, cached P1 outputs)."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # WORKS WITHOUT PIP INSTALL -E
    sys.path.insert(0, str(ROOT / "src"))

from emocare import MODALITIES  # noqa: E402
from emocare.config import add_config_args, config_from_args, path  # noqa: E402


def setup(description: str, extra=None):
    parser = add_config_args(argparse.ArgumentParser(description=description))
    if extra:
        extra(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    return args, cfg


def results_dir(cfg, *parts) -> Path:
    p = path(cfg, "results").joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_logits(cfg, splits: dict, logits: dict, name="p1"):
    """logits[split][m] -> (N, K). Stored with clip ids for alignment checks."""
    arrs = {}
    for s, per_m in logits.items():
        arrs[f"ids_{s}"] = splits[s].clip_ids.astype(str)
        for m in MODALITIES:
            arrs[f"z_{s}_{m}"] = per_m[m]
    np.savez(results_dir(cfg, name) / "logits.npz", **arrs)


def load_logits(cfg, splits: dict, name="p1") -> dict:
    z = np.load(results_dir(cfg, name) / "logits.npz", allow_pickle=False)
    out = {}
    for s in splits:
        if not np.array_equal(z[f"ids_{s}"], splits[s].clip_ids.astype(str)):
            raise RuntimeError(f"clip order of split {s} changed since P1 was run; rerun 03_p1_classifiers.py")
        out[s] = {m: z[f"z_{s}_{m}"] for m in MODALITIES}
    return out


def markdown_table(rows: list[dict], cols: list[str], floatfmt="{:.4f}") -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = [floatfmt.format(r[c]) if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols]
        body += "| " + " | ".join(cells) + " |\n"
    return head + body
