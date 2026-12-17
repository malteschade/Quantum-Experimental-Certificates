"""Shared matplotlib style, color palette, and material-field plots."""

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter

from .study import (
    BUBBLE_RADIUS,
    COLOR_BOUNDS,
    RECEIVER_POSITIONS,
    SHELL_INNER_RADIUS,
    SHELL_OUTER_RADIUS,
)

# Palette matching the schematic in Fig. 1.
INK = "#19334A"
MUTED = "#607583"
GRID = "#CBD5DA"
TEAL = "#007F83"
BLUE = "#325E9B"
GOLD = "#B37017"
RED = "#B84B46"

RECEIVER_COLORS = (BLUE, TEAL, GOLD, RED)

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "qsv_diverging",
    [INK, BLUE, "#9CB7D6", "#F7F9FA", "#E3ACA6", RED, "#7A2322"],
)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "qsv_sequential",
    ["#F7F9FA", GRID, "#7EA0C4", BLUE, INK],
)
DECISION_CMAP = ListedColormap(
    ["#E2F2F2", "#8EA7BD", INK],
    name="qsv_decision",
)


def format_signed_tick(value, _pos=None):
    """Format signed tick labels in mathtext so STIX emits typographic minus signs."""
    if abs(value) < 1e-12:
        return r"$0$"
    return rf"${value:.2g}$"


def format_sci_tick(value, _pos=None):
    """Format nonnegative scientific tick labels in mathtext."""
    if abs(value) < 1e-15:
        return r"$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10.0 ** exponent)
    if exponent == 0:
        return rf"${mantissa:.1f}$"
    return rf"${mantissa:.1f}\times 10^{{{exponent}}}$"


def apply_style():
    """Configure serif typography, STIX mathtext, Type 42 PDF fonts, and colors."""
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig, path, *, dpi=300, tight=False):
    """Write ``fig`` to ``path.pdf`` and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        if fig.get_layout_engine() is not None:
            fig.canvas.draw()
        fig.savefig(
            path.with_suffix(".pdf"),
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            dpi=dpi,
        )
    else:
        fig.savefig(path.with_suffix(".pdf"), dpi=dpi)
    plt.close(fig)


def add_shell_hatch(
    ax,
    inner_radius=SHELL_INNER_RADIUS,
    outer_radius=SHELL_OUTER_RADIUS,
    *,
    alpha=0.45,
    hatch="////",
    zorder=3,
):
    """Draw a hatched annulus covering the source shell inner_radius <= r <= outer_radius."""
    theta_out = np.linspace(0, 2 * np.pi, 129)
    theta_in = np.linspace(2 * np.pi, 0, 129)
    outer = np.column_stack((outer_radius * np.cos(theta_out), outer_radius * np.sin(theta_out)))
    inner = np.column_stack((inner_radius * np.cos(theta_in), inner_radius * np.sin(theta_in)))
    vertices = np.vstack((outer, inner))
    codes = np.concatenate(
        (
            [Path.MOVETO] + [Path.LINETO] * (len(outer) - 2) + [Path.CLOSEPOLY],
            [Path.MOVETO] + [Path.LINETO] * (len(inner) - 2) + [Path.CLOSEPOLY],
        )
    )
    patch = PathPatch(
        Path(vertices, codes),
        facecolor="none",
        edgecolor=MUTED,
        hatch=hatch,
        linewidth=0.0,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _panel(ax, values, title, norm, *, show_xlabel=True, show_ylabel=True):
    n = values.shape[0]
    # Pad one periodic cell at the top/right so pixels cover [-1, 1]^2 cleanly.
    padded = np.pad(values, ((0, 1), (0, 1)), mode="wrap")
    im = ax.imshow(
        padded,
        origin="lower",
        interpolation="nearest",
        cmap=DIVERGING_CMAP,
        norm=norm,
        extent=(-1 - 1 / n, 1 + 1 / n, -1 - 1 / n, 1 + 1 / n),
    )
    add_shell_hatch(ax, SHELL_INNER_RADIUS, SHELL_OUTER_RADIUS, alpha=0.45, zorder=3)
    ax.add_patch(Circle((0, 0), SHELL_INNER_RADIUS, fill=False, ec="white", lw=1.6, zorder=3))
    ax.add_patch(Circle((0, 0), SHELL_INNER_RADIUS, fill=False, ec=INK, lw=0.65, zorder=4))
    ax.add_patch(Circle((0, 0), SHELL_OUTER_RADIUS, fill=False, ec="white", lw=1.4, ls="--", zorder=3))
    ax.add_patch(Circle((0, 0), SHELL_OUTER_RADIUS, fill=False, ec=MUTED, lw=0.65, ls="--", zorder=4))
    for rx, ry in RECEIVER_POSITIONS:
        ax.add_patch(Circle((rx, ry), BUBBLE_RADIUS, fill=False, ec=INK, ls=":", lw=0.8, zorder=4))
    ax.scatter(
        [rx for rx, _ in RECEIVER_POSITIONS],
        [ry for _, ry in RECEIVER_POSITIONS],
        marker="*",
        s=36,
        color=INK,
        edgecolor="white",
        lw=0.55,
        zorder=5,
    )
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    ax.set_title(title, fontsize=8.8, pad=4.5)
    if show_xlabel:
        ax.set_xlabel(r"$x$")
    else:
        ax.tick_params(labelbottom=False)
    if show_ylabel:
        ax.set_ylabel(r"$y$")
    else:
        ax.tick_params(labelleft=False)
    return im


def plot_materials(
    folder,
    levels,
    fields,
    *,
    field_key="speed",
    filename="material_model",
    colorbar_label=r"Wave speed $c(x, y)$; $m = (\rho c^2)^{-1}$, $k = \rho^{-1}$",
):
    """Plot material fields across refinement levels ell on a shared color scale."""
    apply_style()
    columns = 4
    rows = (len(levels) + columns - 1) // columns
    fig, panels = plt.subplots(rows, columns, figsize=(7.6, 2.05 * rows + 0.75), squeeze=False)
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.195, top=0.945, wspace=0.10, hspace=0.24)
    vmin, vmax = COLOR_BOUNDS
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1, vmax=vmax)
    for idx, (ax, level, field) in enumerate(zip(panels.flat, levels, fields)):
        row, col = divmod(idx, columns)
        title = (
            r"Macroscopic base ($\ell = 0$)"
            if level == 0
            else rf"{level} fine layer{'s' if level != 1 else ''} ($\ell = {level}$)"
        )
        im = _panel(
            ax,
            field[field_key],
            title,
            norm,
            show_xlabel=(row == rows - 1),
            show_ylabel=(col == 0),
        )
    for ax in list(panels.flat)[len(levels):]:
        ax.set_visible(False)
    ticks = [vmin, 0.75, 1.0, 1.5, vmax]
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.24, 0.088, 0.52, 0.024]),
        orientation="horizontal",
        ticks=ticks,
        format=FuncFormatter(lambda v, _: f"{v:.2f}"),
    )
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.7)
    cb.set_label(colorbar_label, labelpad=3)
    save_figure(fig, folder / filename)
