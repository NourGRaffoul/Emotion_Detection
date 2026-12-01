"""Configuration loading: YAML with `_base` inheritance and dotted CLI overrides."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base", None)
    if base is not None:
        cfg = _deep_merge(_load_yaml((path.parent / base).resolve()), cfg)
    return cfg


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def get_by_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict:
    """Load a config file. `overrides` are strings like "p3.rho=0.8" (value parsed as YAML)."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    cfg = _load_yaml(path.resolve())
    for ov in overrides:
        key, _, val = ov.partition("=")
        set_by_path(cfg, key.strip(), yaml.safe_load(val))
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def path(cfg: dict, key: str) -> Path:
    """Resolve cfg['paths'][key] against the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config file")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config entry, e.g. p3.rho=0.8")
    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    return load_config(args.config, args.overrides)
