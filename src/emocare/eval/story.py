"""High-level "big story" figures: the few charts a reader needs to follow the main argument.

Each function takes plain numbers (dicts / tuples), so the figures can be drawn from pooled predictions
(scripts/18_story_figures.py) or from the numbers already in the result tables.

Encoding is fixed across all figures:
    colour = how the modalities are fused   (product rule | P3 | deep model's attention head)
    rows / panels = feature set             (hand-crafted | deep | hybrid)
Values are always labelled directly, so nothing depends on colour alone.
"""
from __future__ import annotations

import numpy as np

from .plots import GRID, SERIES, TEXT, TEXT2, _save, _style

FUSER_COLOR = {"product rule": SERIES[0], "P3": SERIES[1], "deep model": SERIES[2]}
FEATURE_COLOR = {"eGeMAPS + blendshapes": SERIES[0], "WavLM + blendshapes": SERIES[1],
                 "WavLM + ResNet": SERIES[2], "deep model": SERIES[3]}


def _plt():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    return plt


def _rows_layout(groups):
    """groups: [(header, [row labels])] -> y positions (top to bottom), header positions."""
    y, ys, heads = 0.0, [], []
    for header, rows in groups:
        heads.append((header, y))
        y -= 0.8
        for _ in rows:
            ys.append(y)
            y -= 1.0
        y -= 0.5
    return np.array(ys), heads


def scoreboard(groups, panels, path, ref=None, title=None):
    """Dot-and-CI chart, one panel per metric, rows grouped by feature set.

    groups: [(feature-set header, [(row label, fuser)])]
    panels: {panel title: {row label: (est, lo, hi)}}   (lo/hi may be None)
    ref:    optional row label drawn as a dashed reference line in every panel
    """
    plt = _plt()
    rows = [r for _, rr in groups for r in rr]
    ys, heads = _rows_layout([(h, rr) for h, rr in groups])
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n + 2.4, 0.42 * (len(ys) + len(heads)) + 1.3), sharey=True)
    axes = np.atleast_1d(axes)
    for k, (ax, (ptitle, vals)) in enumerate(zip(axes, panels.items())):
        ests = [vals[r][0] for r, _ in rows if r in vals]
        los = [vals[r][1] for r, _ in rows if r in vals and vals[r][1] is not None]
        his = [vals[r][2] for r, _ in rows if r in vals and vals[r][2] is not None]
        lo_x, hi_x = min(ests + los), max(ests + his)
        pad = 0.12 * (hi_x - lo_x + 1e-9)
        ax.set_xlim(lo_x - pad, hi_x + 3.2 * pad)
        if ref is not None and ref in vals:
            ax.axvline(vals[ref][0], color=TEXT2, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
        for y, (label, fuser) in zip(ys, rows):
            if label not in vals:
                continue
            est, lo, hi = vals[label]
            c = FUSER_COLOR[fuser]
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=c, linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot(est, y, "o", ms=7, color=c, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ax.text((hi if hi is not None else est) + 0.35 * pad, y, f"{est:.3f}", va="center", ha="left",
                    fontsize=8, color=TEXT)
        _style(ax, ptitle)
        ax.grid(True, axis="x", color=GRID)
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r for r, _ in rows], color=TEXT)
    for header, y in heads:
        axes[0].text(-0.02, y, header, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=9, fontweight="bold", color=TEXT)
    axes[0].set_ylim(min(ys) - 0.7, heads[0][1] + 0.6)
    handles = [plt.Line2D([], [], marker="o", ls="-", color=c, ms=6, lw=2, label=f)
               for f, c in FUSER_COLOR.items() if any(fu == f for _, fu in rows)]
    if ref is not None:
        handles.append(plt.Line2D([], [], color=TEXT2, ls=(0, (3, 3)), lw=0.9, label=f"dashed line: {ref}"))
    # LEGEND BELOW THE PANELS
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0), fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)


def forest(sections, path, xlabel="paired difference in UAR (95% actor-bootstrap CI)", title=None):
    """Forest plot of paired differences. sections: [(section title, [(label, est, lo, hi)])].
    Filled marker = CI excludes 0."""
    plt = _plt()
    ys, heads = _rows_layout([(t, rr) for t, rr in sections])
    rows = [(r, i) for i, (_, rr) in enumerate(sections) for r in rr]
    allv = [v for (r, _) in rows for v in r[1:]]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * (len(ys) + len(heads)) + 1.0))
    span = max(allv) - min(allv)
    right = max(allv) + 0.08 * span
    ax.set_xlim(min(allv) - 0.06 * span, right)
    ax.axvline(0, color=TEXT, linewidth=1, zorder=1)
    for y, ((label, est, lo, hi), sec) in zip(ys, rows):
        c = SERIES[sec % len(SERIES)]
        sig = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=c, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(est, y, "o", ms=7, color=c if sig else "white", markeredgecolor=c, markeredgewidth=1.6, zorder=3)
        # VALUES IN A FIXED RIGHT COLUMN
        ax.text(1.02, y, f"{100 * est:+.1f} pt" + (" *" if sig else ""), transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8, color=TEXT)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r, _ in rows], color=TEXT)
    for t, y in heads:
        ax.text(-0.01, y, t, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                fontweight="bold", color=TEXT)
    ax.set_ylim(min(ys) - 0.7, heads[0][1] + 0.6)
    _style(ax, title, xlabel)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:+.0f}"))
    ax.text(1.0, -0.13, "filled = CI excludes 0 (*); in percentage points", transform=ax.transAxes, ha="right",
            fontsize=8, color=TEXT2)
    _save(fig, path)


def condition_profile(acc, conditions, path, title=None):
    """Dot plot per condition, one dodged row per system (ties stay visible), values labelled.
    acc: {system: {condition: accuracy}}; colours follow FEATURE_COLOR where the name starts with a feature set."""
    plt = _plt()
    systems = list(acc)
    colors = [next((c for k, c in FEATURE_COLOR.items() if s.startswith(k)), SERIES[i % len(SERIES)])
              for i, s in enumerate(systems)]
    step, gap = 0.22, 0.55
    n = len(systems)
    fig, ax = plt.subplots(figsize=(8.0, 0.72 * (n * step + gap) * len(conditions) + 1.4))
    centers = []
    for j, cnd in enumerate(conditions):
        y0 = -j * (n * step + gap)
        centers.append(y0 - (n - 1) * step / 2)
        v = [acc[s][cnd] for s in systems]
        best = max(v)
        for i, c in enumerate(colors):
            y = y0 - i * step
            ax.plot([0, v[i]], [y, y], color=GRID, linewidth=1, zorder=1)
            ax.plot(v[i], y, "o", ms=6.5, color=c, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            ax.text(v[i] + 0.008, y, f"{v[i]:.2f}", va="center", fontsize=7.5,
                    color=TEXT, fontweight="bold" if v[i] == best else "normal")
    ax.set_yticks(centers)
    ax.set_yticklabels([c.replace("_", " ") for c in conditions], color=TEXT)
    vals = [acc[s][c] for s in systems for c in conditions]
    ax.set_xlim(max(0.0, min(vals) - 0.08), min(1.0, max(vals) + 0.07))
    ax.set_ylim(centers[-1] - n * step / 2 - 0.2, (n - 1) * step / 2 - (n - 1) * step / 2 + 0.35)
    _style(ax, title, "accuracy (bold = best in that condition)")
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=s) for s, c in zip(systems, colors)]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    _save(fig, path)


def alarm_tradeoff(systems, path, title=None):
    """Distress alarm: false-alarm rate vs miss rate. systems: {name: (unconstrained (far, miss),
    constrained (far, miss), auroc)}. Arrow = effect of the false-alarm constraint (d)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    sys_handles = []
    for i, (name, (p0, p1, auc)) in enumerate(systems.items()):
        c = FEATURE_COLOR.get(name, SERIES[i % len(SERIES)])
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=6, shrinkB=6))
        ax.plot(*p0, "o", ms=8, color="white", markeredgecolor=c, markeredgewidth=1.8, zorder=3)
        ax.plot(*p1, "o", ms=8, color=c, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        sys_handles.append(plt.Line2D([], [], color=c, lw=2, label=f"{name}  (AUROC {auc:.3f})"))
    _style(ax, title, "false-alarm rate (non-distress clips flagged)", "miss rate (distress clips not flagged)")
    ax.set_xlim(0, max(max(p0[0], p1[0]) for p0, p1, _ in systems.values()) + 0.09)
    ax.set_ylim(0, max(max(p0[1], p1[1]) for p0, p1, _ in systems.values()) + 0.06)
    ax.annotate("better", xy=(0.02, 0.03), xytext=(0.12, 0.13), xycoords="axes fraction", fontsize=8,
                color=TEXT2, arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
    handles = sys_handles + [
        plt.Line2D([], [], marker="o", ls="", color="white", markeredgecolor=TEXT2, ms=7, label="unconstrained (r > 0)"),
        plt.Line2D([], [], marker="o", ls="", color=TEXT2, ms=7, label="with false-alarm constraint (d)")]
    ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    _save(fig, path)


def rho_sweep(curves, rhos, path, title=None):
    """Effect of the group-robust weight rho, small multiples per metric.
    curves: {metric title: {feature set: [value at each rho]}}; rhos: list of rho values."""
    plt = _plt()
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 1.8, 3.4))
    axes = np.atleast_1d(axes)
    for ax, (mt, series) in zip(axes, curves.items()):
        for i, (fs, vals) in enumerate(series.items()):
            c = FEATURE_COLOR.get(fs, SERIES[i % len(SERIES)])
            ax.plot(rhos, vals, "-o", color=c, lw=2, ms=6, markeredgecolor="white", markeredgewidth=1.2)
            ax.text(rhos[-1] + 0.04, vals[-1], f"{vals[-1]:.3f}", va="center", fontsize=8, color=TEXT)
            ax.text(rhos[0] - 0.04, vals[0], f"{vals[0]:.3f}", va="center", ha="right", fontsize=8, color=TEXT)
        ax.set_xticks(rhos)
        ax.set_xlim(rhos[0] - 0.3, rhos[-1] + 0.3)
        _style(ax, mt, "robust weight ρ (0 = no group-robust term)")
    handles = [plt.Line2D([], [], marker="o", color=FEATURE_COLOR.get(fs, SERIES[i]), lw=2, label=fs)
               for i, fs in enumerate(next(iter(curves.values())))]
    axes[-1].legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)


def calibration_dumbbell(experts, path, title=None):
    """ECE before -> after temperature scaling (P2). experts: {name: (ece_before, ece_after, T_mean)}."""
    plt = _plt()
    names = list(experts)
    ys = -np.arange(len(names), dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(names) + 1.5))
    for y, n in zip(ys, names):
        b, a, T = experts[n]
        c = SERIES[0] if a < b else SERIES[1]
        ax.annotate("", xy=(a, y), xytext=(b, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6,
                                                                  shrinkA=5, shrinkB=5))
        ax.plot(b, y, "o", ms=7, color="white", markeredgecolor=TEXT2, markeredgewidth=1.6, zorder=3)
        ax.plot(a, y, "o", ms=7, color=c, markeredgecolor="white", markeredgewidth=1.3, zorder=3)
        ax.text(max(a, b) + 0.006, y, f"{100 * b:.1f}% → {100 * a:.1f}%   (T ≈ {T:.2f})", va="center",
                fontsize=8, color=TEXT)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, color=TEXT)
    ax.set_ylim(ys[-1] - 0.6, 0.6)
    ax.set_xlim(0, max(max(v[:2]) for v in experts.values()) + 0.09)
    _style(ax, title, "expected calibration error (lower is better)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color="white", markeredgecolor=TEXT2, ms=7, label="raw"),
               plt.Line2D([], [], marker="o", ls="", color=SERIES[0], ms=7, label="temperature-scaled: better"),
               plt.Line2D([], [], marker="o", ls="", color=SERIES[1], ms=7, label="temperature-scaled: worse")]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
    _save(fig, path)


def group_heatmap(results, methods, path, ages=("<40", "40-49", ">=50"),
                  conditions=("clean", "video_degraded", "audio_noisy", "video_missing", "audio_missing"),
                  title=None):
    """Accuracy per age band x condition cell (one panel per method) and the difference of the last method
    minus the first (diverging, grey = no change). results: {method: {"group_acc": {"age|cond": acc},
    "group_n": {"age|cond": n}}}."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    # RED = WORSE, BLUE = BETTER, GREY = NO CHANGE
    div = LinearSegmentedColormap.from_list("div", ["#8f1d1e", "#ec4647", "#efefef", "#338ced", "#0e3d7e"])

    def grid(m):
        return np.array([[results[m]["group_acc"].get(f"{a}|{c}", np.nan) for c in conditions] for a in ages])

    mats = {m: grid(m) for m in methods}
    n = np.array([[results[methods[0]]["group_n"].get(f"{a}|{c}", 0) for c in conditions] for a in ages])
    diff = mats[methods[-1]] - mats[methods[0]]
    lo = min(np.nanmin(v) for v in mats.values())
    hi = max(np.nanmax(v) for v in mats.values())
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(3.3 * (len(methods) + 1), 2.6))
    panels = [(m, mats[m], seq, dict(vmin=lo, vmax=hi), "{:.2f}") for m in methods]
    d = np.nanmax(np.abs(diff)) or 1e-3
    panels.append((f"{methods[-1]} − {methods[0]}", diff, div, dict(norm=TwoSlopeNorm(0, -d, d)), "{:+.2f}"))
    for ax, (t, M, cmap, kw, fmt) in zip(axes, panels):
        im = ax.imshow(M, cmap=cmap, aspect="auto", **kw)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                rgb = im.cmap(im.norm(v))[:3]
                dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.5
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if dark else TEXT)
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([c.replace("_", "\n") for c in conditions], fontsize=7.5, color=TEXT2)
        ax.set_yticks(range(len(ages)))
        ax.set_yticklabels(ages, fontsize=8, color=TEXT)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(t, fontsize=10, color=TEXT, loc="left")
        ax.set_xticks(np.arange(-0.5, len(conditions)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ages)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
    axes[0].text(0, 1.22, f"test clips per cell: {int(n.min())}-{int(n.max())}", transform=axes[0].transAxes,
                 fontsize=7.5, color=TEXT2)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)


def age_transfer(models, bands, path, chance=0.5, title=None):
    """AUC per age band for several models (dot + CI, dodged; lines join the ordered bands).
    models: {model: {panel title: [(est, lo, hi) per band]}}; colours in SERIES order."""
    plt = _plt()
    panels = list(next(iter(models.values())))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels) + 2.4, 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(bands), dtype=float)
    off = np.linspace(-0.12, 0.12, len(models))
    for ax, pt in zip(axes, panels):
        ax.axhline(chance, color=TEXT2, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.text(x[-1] + 0.45, chance, "chance", fontsize=7.5, color=TEXT2, va="bottom", ha="right")
        for i, (name, d) in enumerate(models.items()):
            c = SERIES[i % len(SERIES)]
            est = np.array([v[0] for v in d[pt]])
            ax.plot(x + off[i], est, color=c, lw=1.5, zorder=2)
            for xi, (e, lo, hi) in zip(x + off[i], d[pt]):
                ax.plot([xi, xi], [lo, hi], color=c, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(xi, e, "o", ms=7, color=c, markeredgecolor="white", markeredgewidth=1.4, zorder=3)
            ax.text(x[-1] + off[i] + 0.1, est[-1], f"{est[-1]:.2f}", va="center", fontsize=8, color=TEXT)
            ax.text(x[0] + off[i] - 0.1, est[0], f"{est[0]:.2f}", va="center", ha="right", fontsize=8, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(bands)
        ax.set_xlim(-0.55, len(bands) - 0.45)
        _style(ax, pt, "CREMA-D age band", "AUC" if ax is axes[0] else None)
        ax.grid(False, axis="x")
    handles = [plt.Line2D([], [], marker="o", color=SERIES[i % len(SERIES)], lw=2, label=n)
               for i, n in enumerate(models)]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(models), fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)


def transfer_comparison(panels, rows, path, chance=0.5, title=None):
    """Generalisation in both directions.
    panels: {test-set title: {"in": (label, colour index, {row: auc}), "out": (label, colour index, {row: auc})}}.
    Last panel: share of the in-domain above-chance AUC kept after transfer, (out - 0.5) / (in - 0.5)."""
    plt = _plt()
    names = list(panels)
    ys = -np.arange(len(rows), dtype=float)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4.0 * (len(names) + 1) + 1.0, 0.45 * len(rows) + 1.9),
                             sharey=True)
    for ax, name in zip(axes, names):
        (lin, cin, din), (lout, cout, dout) = panels[name]["in"], panels[name]["out"]
        ax.axvline(chance, color=TEXT2, lw=0.9, ls=(0, (3, 3)), zorder=1)
        for y, r in zip(ys, rows):
            if r not in din or r not in dout:
                continue
            ax.plot([dout[r], din[r]], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
            ax.plot(din[r], y, "o", ms=7, color=SERIES[cin], markeredgecolor="white", markeredgewidth=1.3, zorder=3)
            ax.plot(dout[r], y, "o", ms=7, color=SERIES[cout], markeredgecolor="white", markeredgewidth=1.3, zorder=3)
            ax.text(max(din[r], dout[r]) + 0.012, y, f"{din[r]:.2f} → {dout[r]:.2f}", va="center", fontsize=7.5,
                    color=TEXT)
        ax.set_xlim(0.45, 1.08)
        _style(ax, name, "AUC")
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ax = axes[-1]
    for k, name in enumerate(names):
        (_, _, din), (lout, cout, dout) = panels[name]["in"], panels[name]["out"]
        for y, r in zip(ys, rows):
            if r not in din or r not in dout:
                continue
            kept = (dout[r] - chance) / (din[r] - chance)
            yy = y + (0.13 if k == 0 else -0.13)
            ax.plot([0, kept], [yy, yy], color=SERIES[cout], lw=1.2, alpha=0.5, zorder=1)
            ax.plot(kept, yy, "o", ms=6.5, color=SERIES[cout], markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            ax.text(kept + 0.03, yy, f"{100 * kept:.0f}%", va="center", fontsize=7.5, color=TEXT)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    _style(ax, "Share of in-domain skill kept", "(AUC transfer − 0.5) / (AUC in-domain − 0.5)")
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(rows, color=TEXT)
    axes[0].set_ylim(ys[-1] - 0.6, 0.6)
    labels = {}
    for name in names:
        for key in ("in", "out"):
            lab, c, _ = panels[name][key]
            labels.setdefault(lab, c)
    handles = [plt.Line2D([], [], marker="o", ls="", color=SERIES[c], ms=7, label=l) for l, c in labels.items()]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
               fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    _save(fig, path)
