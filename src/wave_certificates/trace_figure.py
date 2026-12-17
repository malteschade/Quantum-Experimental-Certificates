"""Plot receiver pressure traces across all ensemble seeds."""

from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .material_figure import (
    GRID,
    INK,
    MUTED,
    RECEIVER_COLORS,
    apply_style,
    save_figure,
)
from .study import FINEST_GRID, MAX_LEVEL, SEEDS, T_FOCUS, T_MAX
from .waves import generate_source, material_fields, material_spec, propagate


def _seed_trace(seed):
    fields = material_fields(FINEST_GRID, MAX_LEVEL, material_spec(seed), include_speed=False)
    b0 = generate_source(fields)
    return seed, propagate(fields, FINEST_GRID, source=b0)


def compute_traces(workers=4):
    """Compute forward receiver pressure traces for all seeds on the finest grid."""
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_seed_trace, seed): seed for seed in SEEDS}
        for finished in as_completed(pending):
            seed, trace = finished.result()
            results[seed] = trace
            print(f"Completed traces for seed {seed}", flush=True)
    return np.stack([results[seed] for seed in SEEDS], axis=0)


def plot_traces(folder, traces):
    """Plot a grid of receiver pressure traces with shape (n_seeds, n_steps, n_rec)."""
    apply_style()
    n_steps = traces.shape[1]
    times = T_MAX * np.arange(n_steps) / n_steps
    cols = min(5, len(SEEDS))
    rows = (len(SEEDS) + cols - 1) // cols
    fig_h = 2.6 if rows == 1 else 4.15
    fig, axes = plt.subplots(
        rows, cols, figsize=(7.6, fig_h), sharex=True, sharey=True, squeeze=False
    )
    top = 0.80 if rows == 1 else 0.865
    bottom = 0.20 if rows == 1 else 0.13
    fig.subplots_adjust(left=0.095, right=0.985, bottom=bottom, top=top, wspace=0.08, hspace=0.34)

    focus_index = int(round((T_FOCUS / T_MAX) * n_steps))
    focus_time = float(times[focus_index])
    vmin, vmax = float(traces.min()), float(traces.max())
    pad = 0.08 * (vmax - vmin) if vmax > vmin else 1e-6
    ylim = (vmin - pad, vmax + pad)
    n_rec = traces.shape[2]

    for ax, seed, rec_series in zip(axes.flat, SEEDS, traces):
        energy = float(np.sum(rec_series * rec_series))
        ax.axhline(0.0, color=GRID, lw=0.6, zorder=0)
        ax.axvline(focus_time, color=MUTED, ls=":", lw=0.65, zorder=0)
        for r_idx in range(n_rec):
            color = RECEIVER_COLORS[r_idx % len(RECEIVER_COLORS)]
            series = rec_series[:, r_idx]
            ax.plot(times, series, color=color, lw=0.9, alpha=0.92, zorder=2 + r_idx)
            ax.scatter(
                [focus_time],
                [series[focus_index]],
                s=12,
                color=INK,
                edgecolor="white",
                linewidth=0.35,
                zorder=6,
            )
        ax.set_xlim(0.0, T_MAX)
        ax.set_ylim(*ylim)
        ticks = [0.25 * k for k in range(int(np.floor(T_MAX / 0.25 + 1e-9)) + 1)]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"Seed {seed}", loc="left", fontsize=8.6, pad=3)
        ax.set_title(
            rf"$\|\mathbf{{x}}_0\|_2^2={energy:.2f}$",
            loc="right",
            fontsize=7.8,
            color=MUTED,
            pad=3,
        )

    for ax in list(axes.flat)[len(SEEDS):]:
        ax.set_visible(False)

    fig.supxlabel(r"Time $t$", y=0.025, fontsize=9.5)
    fig.supylabel(r"Receiver pressure $p$", x=0.015, fontsize=9.5)
    handles = [
        Line2D([], [], color=RECEIVER_COLORS[idx % len(RECEIVER_COLORS)], lw=1.1,
               label=f"Receiver {idx + 1}")
        for idx in range(n_rec)
    ] + [
        Line2D([], [], color=MUTED, ls=":", lw=0.85, label=rf"Focus time $t = {T_FOCUS:g}$"),
        Line2D([], [], marker="o", ms=4.0, ls="none", color=INK, label="Focus sample"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=len(handles),
        frameon=False,
        fontsize=8.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    save_figure(fig, folder / "receiver_traces_p")
