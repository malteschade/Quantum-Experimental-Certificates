"""Compute and render the selected manuscript and supplementary figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from .material_figure import (
    BLUE,
    DECISION_CMAP,
    GOLD,
    GRID,
    INK,
    MUTED,
    TEAL,
    apply_style,
    plot_materials,
    save_figure,
)
from .study import (
    FINEST_GRID,
    GRID_WIDTHS,
    LEVELS,
    MAX_LEVEL,
    PLOT_SEED,
    SEEDS,
    T_MAX,
    TOLERANCES,
)
from .waves import generate_source, material_fields, material_spec, propagate

COLORS = (BLUE, GOLD)
MARKERS = ("o", "s")


def material(folder):
    spec = material_spec(PLOT_SEED)
    fields = []
    for level in LEVELS:
        sampled = material_fields(FINEST_GRID, level, spec, include_speed=True, include_density=True)
        fields.append({"speed": sampled["speed"], "rho": sampled["rho"]})
    plot_materials(folder, LEVELS, fields)
    plot_materials(
        folder,
        LEVELS,
        fields,
        field_key="rho",
        filename="density_model",
        colorbar_label=r"Density $\rho(x, y)$; $m = (\rho c^2)^{-1}$, $k = \rho^{-1}$",
    )


def source(folder):
    from .source_figure import plot_source

    fields = material_fields(FINEST_GRID, MAX_LEVEL, material_spec(PLOT_SEED), include_speed=False)
    plot_source(folder, *generate_source(fields))


def evolution(folder):
    from .evolution_figure import plot_evolution

    fields = material_fields(FINEST_GRID, MAX_LEVEL, material_spec(PLOT_SEED), include_speed=False)
    indices = np.array([0, FINEST_GRID // 4, FINEST_GRID // 2, 3 * FINEST_GRID // 4, FINEST_GRID - 1])
    receiver_traces, snapshots = propagate(
        fields, source=generate_source(fields), snapshot_indices=indices
    )
    times = T_MAX * np.arange(FINEST_GRID) / FINEST_GRID
    plot_evolution(folder, times, receiver_traces, indices, snapshots)


def traces(folder, workers=4):
    from .trace_figure import compute_traces, plot_traces

    plot_traces(folder, compute_traces(workers))


def _points_for(rows, axis, c_e):
    return sorted(
        (r for r in rows if r["axis"] == axis and float(r["c_E"]) == c_e),
        key=lambda r: float(r["point"]),
    )


def _coordinates(axis, points):
    values = np.asarray(points, dtype=float)
    return np.log2(values / GRID_WIDTHS[0]) if axis == "resolution" else values


def _format_xaxis(ax, axis):
    if axis == "resolution":
        labels = GRID_WIDTHS
        major = [n for n in GRID_WIDTHS if n == GRID_WIDTHS[0] or n & (n - 1) == 0]
        xlabel = "Native grid width"
    elif axis == "complexity":
        labels = LEVELS
        major = list(range(MAX_LEVEL + 1))
        xlabel = "Material level"
    else:
        labels = SEEDS
        major = list(SEEDS) if len(SEEDS) <= 6 else [0, 3, 6, SEEDS[-1]]
        xlabel = "Sorted candidate seed rank"
    x = _coordinates(axis, labels)
    ax.set_xticks(_coordinates(axis, major), [f"{n:g}" for n in major])
    ax.set_xticks(_coordinates(axis, [n for n in labels if n not in major]), minor=True)
    ax.tick_params(axis="x", which="minor", length=2.0, width=0.55)
    ax.set_xlabel(xlabel)
    margin = 0.045 * (x[-1] - x[0])
    ax.set_xlim(x[0] - margin, x[-1] + margin)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _plot_spread(ax, rows, metric, color, marker, *, dashed=False, x=None):
    if x is None:
        x = np.arange(len(rows))
    mean = np.array([float(r[metric + "_mean"]) for r in rows])
    sd = np.array([float(r[metric + "_sd"]) for r in rows])
    floor = 1 if metric in ("spectral_ratio", "baseline_ratio", "acquisition_calls") else 0
    ax.fill_between(
        x,
        np.maximum(floor, mean - sd),
        mean + sd,
        color=color,
        alpha=0.09 if dashed else 0.17,
        lw=0,
    )
    ax.plot(
        x,
        mean,
        "--" if dashed else "-",
        color=color,
        marker=marker,
        ms=4.3,
        mfc="white" if dashed else color,
        mew=0.8,
        lw=1.35,
    )


def certificate_figure(rows, folder):
    """Plot Fig. 7: spectral-resolution ratios and acquisition counts."""
    apply_style()
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.75), sharey="row")
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.105, top=0.865, wspace=0.13, hspace=0.38)
    for column, axis in enumerate(("resolution", "complexity")):
        for c_e, color, marker in zip(TOLERANCES, COLORS, MARKERS):
            selected = _points_for(rows, axis, c_e)
            x = _coordinates(axis, [float(r["point"]) for r in selected])
            _plot_spread(axs[0, column], selected, "baseline_ratio", color, None, dashed=True, x=x)
            _plot_spread(axs[0, column], selected, "spectral_ratio", color, marker, x=x)
            _plot_spread(axs[1, column], selected, "acquisition_calls", color, marker, x=x)
        for ax in axs[:, column]:
            _format_xaxis(ax, axis)
            ax.set_yscale("log", base=2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
            ax.set_ylim(bottom=0.86)
        title = (
            "Full material under grid refinement"
            if axis == "resolution"
            else "Material refinement on the finest grid"
        )
        axs[0, column].set_title(title, loc="left", fontsize=9.6, pad=5)
    axs[0, 0].set_ylabel(r"Spectral-resolution ratio $\|\bar{\mathbf{x}}_T\|_2/\hat{\lambda}$")
    axs[1, 0].set_ylabel("Forward + adjoint acquisitions")
    handles = [
        Line2D([], [], color=c, marker=m, ms=4.5, lw=1.35, label=rf"$c_E = {c_e:g}$")
        for c, m, c_e in zip(COLORS, MARKERS, TOLERANCES)
    ]
    handles.append(
        Line2D([], [], ls="--", color=MUTED, lw=1.35, label=r"Baseline threshold ($\lambda_1$)")
    )
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=False,
        fontsize=8.8,
        columnspacing=1.5,
    )
    save_figure(fig, folder / "certification_scaling", tight=True)


def seed_decisions_figure(pairs, folder):
    """Plot Fig. 8: cross-seed verification decision matrices."""
    tolerances = sorted(TOLERANCES)
    score_map = {"A": 0.0, "I": 0.5, "R": 1.0}
    boundaries = [-0.25, 0.25, 0.75, 1.25]
    norm = BoundaryNorm(boundaries, DECISION_CMAP.N)
    seeds = sorted({int(r["target_seed"]) for r in pairs})
    n_seeds = len(seeds)
    seed_index = {s: idx for idx, s in enumerate(seeds)}

    apply_style()
    fig, axes = plt.subplots(
        1, len(tolerances), figsize=(7.4, 3.45), layout="constrained", sharey=True
    )
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, wspace=0.04, hspace=0)
    for ax, c_e in zip(axes, tolerances):
        selected = [r for r in pairs if float(r["c_E"]) == c_e]
        if len(selected) != n_seeds * n_seeds:
            raise ValueError("Incomplete cross-seed decision matrix")
        score = np.empty((n_seeds, n_seeds))
        off_counts = {"A": 0, "I": 0, "R": 0}
        for row in selected:
            i = seed_index[int(row["target_seed"])]
            j = seed_index[int(row["candidate_seed"])]
            state = row["state"]
            score[i, j] = score_map[state]
            if i != j:
                off_counts[state] += 1
        im = ax.pcolormesh(
            np.arange(n_seeds + 1) - 0.5,
            np.arange(n_seeds + 1) - 0.5,
            score,
            cmap=DECISION_CMAP,
            norm=norm,
            shading="flat",
            edgecolors="none",
            antialiased=False,
            rasterized=False,
        )
        ax.set(aspect="equal", xlim=(-0.5, n_seeds - 0.5), ylim=(n_seeds - 0.5, -0.5))
        ax.set_title(
            rf"$c_E = {c_e:g}$  (off-diag: {off_counts['A']} A, {off_counts['I']} I, {off_counts['R']} R)",
            fontsize=9.2,
            pad=6,
        )
        labels = [str(s) for s in seeds]
        ax.set_xticks(range(n_seeds), labels, fontsize=8.5)
        ax.set_yticks(range(n_seeds), labels, fontsize=8.5)
        ax.set_xlabel("Candidate model seed")
        ax.xaxis.set_minor_locator(FixedLocator(np.arange(-0.5, n_seeds, 1)))
        ax.yaxis.set_minor_locator(FixedLocator(np.arange(-0.5, n_seeds, 1)))
        ax.grid(which="minor", lw=0.55, color="#9EB0BC")
        ax.tick_params(which="both", length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(0.75)
    axes[0].set_ylabel("Target experiment seed")
    cb = fig.colorbar(
        im,
        ax=axes,
        shrink=0.84,
        pad=0.025,
        boundaries=boundaries,
        ticks=[0.0, 0.5, 1.0],
        spacing="uniform",
        drawedges=True,
    )
    cb.ax.set_yticklabels(["Accepted", "Inconclusive", "Rejected"])
    cb.ax.tick_params(length=0, pad=4)
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.75)
    cb.solids.set_rasterized(False)
    cb.set_label("Verification decision", labelpad=5)
    save_figure(fig, folder / "seed_decisions", tight=True)


def gamma_figure(rows, folder):
    """Plot Fig. 9: projector discrepancy gamma(lambda) against Eqs. (173)-(174)."""
    apply_style()
    n_tol = len(TOLERANCES)
    fig, axs = plt.subplots(n_tol, 2, figsize=(7.4, 4.85), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.105, top=0.845, wspace=0.11, hspace=0.38)
    for column, axis in enumerate(("complexity", "seeds")):
        for i, c_e in enumerate(TOLERANCES):
            ax = axs[i, column]
            selected = _points_for(rows, axis, c_e)
            x = _coordinates(axis, [float(r["point"]) for r in selected])
            for key, c, m in zip(("gamma_full", "gamma_half"), COLORS, MARKERS):
                _plot_spread(ax, selected, key, c, m, x=x)
            ax.axhline(float(selected[0]["gap_bound"]), color=INK, ls="--", lw=1.1)
            ax.plot(
                x,
                [float(r["acceptance_bound_mean"]) for r in selected],
                color=TEAL,
                ls=":",
                lw=1.45,
            )
            ax.set_yscale("symlog", linthresh=1e-5)
            ax.set_ylim(-1e-6, 1.2)
            ax.set_yticks(
                [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1],
                ["0", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"],
            )
            _format_xaxis(ax, axis)
            label = "Material refinement" if axis == "complexity" else "Cross-seed candidates"
            ax.set_title(rf"{label}, $c_E = {c_e:g}$", loc="left", fontsize=9.5, pad=5)
            if column == 0:
                ax.set_ylabel(r"Projector discrepancy $\gamma(\lambda)$")
    handles = [
        Line2D([], [], color=COLORS[0], marker=MARKERS[0], ms=4.5, lw=1.35, label="Full cutoff"),
        Line2D([], [], color=COLORS[1], marker=MARKERS[1], ms=4.5, lw=1.35, label="Half cutoff"),
        Line2D([], [], color=INK, ls="--", lw=1.1, label="Sufficient gap bound"),
        Line2D([], [], color=TEAL, ls=":", lw=1.45, label="Mean sufficient acceptance bound"),
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        frameon=False,
        fontsize=8.6,
        columnspacing=1.6,
    )
    save_figure(fig, folder / "projector_gamma", tight=True)


def render(requested, folder, workers=4):
    """Recompute and write all plots named in ``requested`` to ``folder``."""
    folder = Path(folder)
    if "material" in requested:
        material(folder)
    if "source" in requested:
        source(folder)
    if "evolution" in requested:
        evolution(folder)
    numerical = requested - {"material", "source", "evolution", "traces"}
    if numerical:
        from .experiment import compute

        compute_req = numerical | ({"traces"} if "traces" in requested else set())
        costs, gammas, seed_matrix, trace_array = compute(compute_req, workers)
        if "traces" in requested:
            from .trace_figure import plot_traces

            plot_traces(folder, trace_array)
        if "certificates" in numerical:
            certificate_figure(costs, folder)
        if "projectors" in numerical:
            gamma_figure(gammas, folder)
        if "seeds" in numerical:
            seed_decisions_figure(seed_matrix, folder)
    elif "traces" in requested:
        traces(folder, workers)
