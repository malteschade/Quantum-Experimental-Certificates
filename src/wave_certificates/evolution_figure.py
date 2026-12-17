"""Plot wavefield snapshots aligned with the receiver pressure traces."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .material_figure import (
    DIVERGING_CMAP,
    GRID,
    INK,
    MUTED,
    RECEIVER_COLORS,
    add_shell_hatch,
    apply_style,
    format_signed_tick,
    save_figure,
)
from .study import RECEIVER_POSITIONS, SHELL_INNER_RADIUS, SHELL_OUTER_RADIUS


def plot_evolution(folder, times, receiver_traces, snapshot_indices, snapshots):
    """Plot 4x4 cell-averaged pressure snapshots aligned with the four receiver traces."""
    apply_style()
    fig = plt.figure(figsize=(7.6, 4.35))
    trace_ax = fig.add_axes([0.155, 0.225, 0.72, 0.240])
    pressures = np.asarray(receiver_traces)
    snapshot_times = times[snapshot_indices]
    trace_ax.axhline(0.0, color=GRID, lw=0.65, zorder=0)
    for idx in range(pressures.shape[1]):
        color = RECEIVER_COLORS[idx % len(RECEIVER_COLORS)]
        series = pressures[:, idx]
        trace_ax.plot(times, series, color=color, lw=1.15, label=f"Receiver {idx + 1}", zorder=2)
        trace_ax.scatter(
            snapshot_times,
            series[snapshot_indices],
            s=18,
            color=INK,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
            clip_on=False,
        )
    labels = [f"{time:.3g}" for time in snapshot_times]
    trace_ax.set_xticks(snapshot_times, labels)
    trace_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    trace_ax.set(
        xlim=(times[0], times[-1]),
        xlabel=r"Time $t$",
        ylabel=r"Receiver pressure $p$",
    )
    trace_ax.grid(axis="y", color=GRID, lw=0.6)
    trace_ax.spines[["top", "right"]].set_visible(False)
    trace_ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.0,
        ncol=pressures.shape[1],
        handlelength=1.4,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    n = snapshots.shape[1]
    # Average 4x4 cells for display; propagation runs on the full grid.
    block = 4
    display_n = n // block
    displayed = snapshots.reshape(len(snapshots), display_n, block, display_n, block).mean(
        axis=(2, 4)
    )
    edges = 2 * (np.arange(display_n + 2) * block - 0.5) / n - 1.0
    peak = float(np.max(np.abs(displayed)))
    norm = SymLogNorm(linthresh=peak * 0.03, vmin=-peak, vmax=peak, base=10)
    panel_width = 0.158
    panel_height = panel_width * fig.get_figwidth() / fig.get_figheight()
    left, bottom, width, height = trace_ax.get_position().bounds
    # Align panel centers with the snapshot times on the trace axis.
    centers = left + width * (snapshot_times - times[0]) / (times[-1] - times[0])
    rx = [pt[0] for pt in RECEIVER_POSITIONS]
    ry = [pt[1] for pt in RECEIVER_POSITIONS]
    for i, (center, time, label, snapshot) in enumerate(
        zip(centers, snapshot_times, labels, displayed)
    ):
        ax = fig.add_axes([center - panel_width / 2, 0.590, panel_width, panel_height])
        im = ax.pcolormesh(
            edges,
            edges,
            np.pad(snapshot, ((0, 1), (0, 1)), mode="wrap"),
            shading="flat",
            cmap=DIVERGING_CMAP,
            norm=norm,
            edgecolors="none",
            antialiased=False,
            rasterized=True,
        )
        ax.scatter(rx, ry, s=30, marker="o", facecolors="none", edgecolor="white", linewidth=1.35, zorder=4)
        ax.scatter(rx, ry, s=30, marker="o", facecolors="none", edgecolor=INK, linewidth=0.7, zorder=5)
        if i == 0:
            add_shell_hatch(ax, SHELL_INNER_RADIUS, SHELL_OUTER_RADIUS, alpha=0.35, zorder=3)
            ax.add_patch(Circle((0, 0), SHELL_INNER_RADIUS, fill=False, ec=MUTED, lw=0.6, ls="--", zorder=4))
            ax.add_patch(Circle((0, 0), SHELL_OUTER_RADIUS, fill=False, ec=MUTED, lw=0.6, ls="--", zorder=4))
        ax.set(
            aspect="equal",
            xlim=(-1, 1),
            ylim=(-1, 1),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
            xlabel=r"$x$",
        )
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"$y$", labelpad=1.5)
        ax.set_title(rf"({chr(97 + i)}) $t = {label}$", fontsize=9.0, pad=4)
        trace_ax.axvline(time, color=MUTED, ls=":", lw=0.65, zorder=0)
        fig.add_artist(
            Line2D(
                [center, center],
                [bottom + height, 0.500],
                transform=fig.transFigure,
                color=MUTED,
                ls=":",
                lw=0.65,
            )
        )

    cax = fig.add_axes([0.24, 0.092, 0.52, 0.022])
    ticks = peak * np.array([-1, -0.1, 0, 0.1, 1])
    cb = fig.colorbar(
        im,
        cax=cax,
        orientation="horizontal",
        ticks=ticks,
        format=FuncFormatter(format_signed_tick),
    )
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.7)
    cb.set_label(
        rf"Energy-weighted pressure (${block}\times{block}$ cell averages; symmetric log)",
        labelpad=3,
    )
    handles = [
        Line2D(
            [], [], marker="o", ms=5.5, ls="none", color=INK,
            markerfacecolor="none", markeredgewidth=0.85,
            label=f"Receivers ({len(RECEIVER_POSITIONS)})",
        ),
        Line2D(
            [], [], marker="o", ms=4.5, ls="none", color=INK,
            label="Snapshot times",
        ),
        Patch(
            facecolor="none", edgecolor=MUTED, hatch="////", alpha=0.6,
            label=rf"Source shell ($t = 0$; ${SHELL_INNER_RADIUS:g} \leq r \leq {SHELL_OUTER_RADIUS:g}$, $v_x, v_y$)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    save_figure(fig, folder / "wave_evolution")
