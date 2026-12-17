"""Plot the exterior velocity-shell source b_0 and its energy density."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm, SymLogNorm
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter

from .material_figure import (
    DIVERGING_CMAP,
    INK,
    MUTED,
    SEQUENTIAL_CMAP,
    apply_style,
    format_sci_tick,
    format_signed_tick,
    save_figure,
)
from .study import (
    BUBBLE_RADIUS,
    RECEIVER_POSITIONS,
    SHELL_INNER_RADIUS,
    SHELL_OUTER_RADIUS,
)


def _show_field(ax, data, norm, cmap, title, *, extent, xlabel=True, ylabel=True):
    padded = np.pad(data, ((0, 1), (0, 1)), mode="wrap")
    im = ax.imshow(
        padded,
        origin="lower",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        extent=extent,
    )
    for radius in (SHELL_INNER_RADIUS, SHELL_OUTER_RADIUS):
        ax.add_patch(Circle((0, 0), radius, fill=False, ec="white", lw=1.5, ls="--", zorder=3))
        ax.add_patch(Circle((0, 0), radius, fill=False, ec=MUTED, lw=0.65, ls="--", zorder=4))
    for rx, ry in RECEIVER_POSITIONS:
        ax.add_patch(Circle((rx, ry), BUBBLE_RADIUS, fill=False, ec=INK, ls=":", lw=0.75, zorder=4))
    ax.scatter(
        [rx for rx, _ in RECEIVER_POSITIONS],
        [ry for _, ry in RECEIVER_POSITIONS],
        marker="*",
        s=38,
        color=INK,
        edgecolor="white",
        lw=0.55,
        zorder=5,
    )
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    ax.set_title(title, fontsize=9.2, pad=5)
    if xlabel:
        ax.set_xlabel(r"$x$")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel(r"$y$")
    else:
        ax.tick_params(labelleft=False)
    return im


def plot_source(folder, vx, vy):
    """Plot the normalized exterior velocity source (v_x, v_y) and v_x^2 + v_y^2."""
    apply_style()
    n = vx.shape[0]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.15))
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.285, top=0.905, wspace=0.10)

    peak = float(max(np.max(np.abs(vx)), np.max(np.abs(vy))))
    signed_norm = SymLogNorm(linthresh=peak * 0.03, vmin=-peak, vmax=peak, base=10)
    # Sum staggered components at matching array indices for display.
    energy_density = vx * vx + vy * vy
    energy_vmax = float(np.max(energy_density))
    energy_norm = PowerNorm(gamma=0.25, vmin=0.0, vmax=energy_vmax)

    base = (-1 - 1 / n, 1 + 1 / n, -1 - 1 / n, 1 + 1 / n)
    shift_x = (-1, 1 + 2 / n, -1 - 1 / n, 1 + 1 / n)
    shift_y = (-1 - 1 / n, 1 + 1 / n, -1, 1 + 2 / n)

    shares = [float(np.vdot(arr, arr)) for arr in (vx, vy)]
    panels = [
        (
            axes[0], vx, signed_norm, DIVERGING_CMAP,
            rf"(a) Velocity $v_x$ ({100 * shares[0]:.1f}% energy)", shift_x, True, True,
        ),
        (
            axes[1], vy, signed_norm, DIVERGING_CMAP,
            rf"(b) Velocity $v_y$ ({100 * shares[1]:.1f}% energy)", shift_y, True, False,
        ),
        (
            axes[2], energy_density, energy_norm, SEQUENTIAL_CMAP,
            r"(c) Kinetic energy density $v_x^2 + v_y^2$", base, True, False,
        ),
    ]
    images = [
        _show_field(ax, data, norm, cmap, title, extent=extent, xlabel=xlab, ylabel=ylab)
        for ax, data, norm, cmap, title, extent, xlab, ylab in panels
    ]

    cax_signed = fig.add_axes([0.085, 0.125, 0.52, 0.032])
    ticks = peak * np.array([-1, -0.1, 0, 0.1, 1])
    cb_signed = fig.colorbar(
        images[0],
        cax=cax_signed,
        orientation="horizontal",
        ticks=ticks,
        format=FuncFormatter(format_signed_tick),
    )
    cb_signed.solids.set_rasterized(False)
    cb_signed.solids.set_edgecolor("face")
    cb_signed.outline.set_edgecolor(INK)
    cb_signed.outline.set_linewidth(0.7)
    cb_signed.set_label(r"Signed amplitude (symmetric log)", labelpad=3)

    cax_energy = fig.add_axes([0.66, 0.125, 0.28, 0.032])
    energy_ticks = [0.0, energy_vmax * 0.25, energy_vmax]
    cb_energy = fig.colorbar(
        images[2],
        cax=cax_energy,
        orientation="horizontal",
        ticks=energy_ticks,
        format=FuncFormatter(format_sci_tick),
    )
    cb_energy.solids.set_rasterized(False)
    cb_energy.solids.set_edgecolor("face")
    cb_energy.outline.set_edgecolor(INK)
    cb_energy.outline.set_linewidth(0.7)
    cb_energy.set_label(r"Local energy density ($\gamma = 0.25$)", labelpad=3)

    save_figure(fig, folder / "source_b0")
