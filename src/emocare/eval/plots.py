"""Static report figures (matplotlib). Fixed categorical order; thin marks; recessive axes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")  # KEEPS OUTSIDE LEGENDS IN FRAME
    import matplotlib.pyplot as plt
    plt.close(fig)


def reliability_diagram(curves: dict, path, n_bins=15):
    """curves: name -> (probs, y). One panel per curve: accuracy per confidence bin vs diagonal."""
    import matplotlib.pyplot as plt
    from .metrics import ece, reliability_bins
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), squeeze=False)
    for ax, (name, (P, y)) in zip(axes[0], curves.items()):
        b = reliability_bins(P, y, n_bins)
        centers = (b["edges"][:-1] + b["edges"][1:]) / 2
        w = (b["edges"][1] - b["edges"][0]) * 0.85
        keep = b["count"] > 0
        ax.bar(centers[keep], b["acc"][keep], width=w, color=SERIES[0], edgecolor="white", linewidth=1)
        ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        _style(ax, f"{name}\nECE = {100 * ece(P, y, n_bins):.2f}%", "confidence", "accuracy")
    _save(fig, path)


def weight_vs_quality(model, dims_names: dict, path, grid=np.linspace(0, 1, 51)):
    """w_m(q) when sweeping one indicator q_j over [0,1] with the others fixed at 1."""
    import matplotlib.pyplot as plt
    mods = list(dims_names)
    fig, axes = plt.subplots(1, len(mods), figsize=(4 * len(mods), 3.2), squeeze=False)
    for ax, m in zip(axes[0], mods):
        names = dims_names[m]
        for j, nm in enumerate(names):
            Q = np.ones((len(grid), len(names)))
            Q[:, j] = grid
            ax.plot(grid, model.weight(m, Q), color=SERIES[j % len(SERIES)], linewidth=2, label=nm)
        ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle=":")
        ax.legend(frameon=False, fontsize=8)
        _style(ax, {"a": "audio", "v": "vision"}.get(m, m) + " reliability weight", "indicator value", "w_m(q)")
    _save(fig, path)


def tradeoff(points: dict, path, xlabel="false-alarm rate", ylabel="miss rate", title="Distress alarm trade-off",
             curves: dict | None = None):
    """points: name -> list of (x, y, label), drawn as lines with markers (one per fitted model).
    curves: name -> (xs, ys), drawn as plain lines (e.g. a baseline's ROC over all thresholds)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    k = 0
    for name, (xs, ys) in (curves or {}).items():
        ax.plot(xs, ys, color=SERIES[k % len(SERIES)], linewidth=1.5, label=name)
        k += 1
    for name, pts in points.items():
        pts = sorted(pts)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(xs, ys, color=SERIES[k % len(SERIES)], linewidth=2, marker="o", markersize=6, label=name)
        for x, y, lab in pts:
            if lab is not None:
                ax.annotate(f"{lab:g}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, color=TEXT2)
        k += 1
    ax.legend(frameon=False, fontsize=8)
    _style(ax, title, xlabel, ylabel)
    _save(fig, path)


def group_bars(results: dict, path, metric_key="group_acc", title="Per-group accuracy (test)"):
    """results: method -> summary dict containing results[method][metric_key] = {group: acc}."""
    import matplotlib.pyplot as plt
    methods = list(results)
    groups = sorted(set().union(*[results[m][metric_key].keys() for m in methods]))
    x = np.arange(len(groups))
    w = 0.8 / len(methods)
    # LEGEND OUTSIDE, RIGHT
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(groups) * len(methods) / 2) + 1.8, 3.8))
    for k, m in enumerate(methods):
        vals = [results[m][metric_key].get(g, np.nan) for g in groups]
        ax.bar(x + (k - (len(methods) - 1) / 2) * w, vals, width=w * 0.92, color=SERIES[k % len(SERIES)],
               label=m, edgecolor="white", linewidth=1)
    ax.set_xticks(x, groups, rotation=60, ha="right", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_ylim(0, 1.0)
    _style(ax, title, None, "accuracy")
    _save(fig, path)
