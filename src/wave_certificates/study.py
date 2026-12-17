"""Experiment parameters and ensemble summary statistics (Appendix G 3)."""

import numpy as np

# Ensemble seeds, grid widths M^{1/2}, and material-complexity levels ell.
SEEDS = tuple(range(10))
PLOT_SEED = 0
GRID_WIDTHS = (96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512)
FINEST_GRID = GRID_WIDTHS[-1]
MAX_LEVEL = 7
LEVELS = tuple(range(MAX_LEVEL + 1))

# Material generator parameters (Appendix G 3).
BACKGROUND_SEED = 9990
BACKGROUND_AMP = 0.08  # a_bg
WAVELENGTH_MAX = 0.16  # lambda_0
WAVELENGTH_MIN = 0.05  # lambda_6
BETA_M = 0.55          # beta_m (compressibility saturation)
BETA_K = 0.45          # beta_k (inverse-density saturation)
SATURATION_GAIN = 2.4  # g
TAPER_WIDTH = 0.04     # w_taper
COLOR_BOUNDS = (0.5, 2.0)

# Acquisition geometry on [-1, 1)^2.
SHELL_INNER_RADIUS = 0.5
SHELL_OUTER_RADIUS = 0.7
C_HOM = 1.0
RHO_HOM = 1.0
BUBBLE_RADIUS = 0.05  # r_b
RECEIVER_SEED = 12345
RECEIVER_COUNT = 4
RECEIVER_MAX_RADIUS = 0.38
RECEIVER_MIN_SEPARATION = 0.25

# Time interval and target pulse (Appendix G 3).
T_FOCUS = 0.85
T_MAX = (4 / 3) * T_FOCUS  # 17 / 15
PULSE_SIGMA_SAMPLES = 8.0  # sigma_t / dt

# Verification tolerances and Lanczos bisection parameters.
TOLERANCES = (0.02, 0.002)     # c_E
GAP_RATIO = 1.0                # Delta = GAP_RATIO * c_E
EPS_OPT = 1e-6                 # epsilon_opt
STOP_FACTOR = 1.5              # kappa
BISECTION_REL_TOL = 2.0 ** -8


def sample_receivers(
    seed=RECEIVER_SEED,
    count=RECEIVER_COUNT,
    max_radius=RECEIVER_MAX_RADIUS,
    min_separation=RECEIVER_MIN_SEPARATION,
):
    """Draw fixed interior receiver positions uniformly by area in r <= max_radius."""
    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < count:
        radius = max_radius * np.sqrt(rng.uniform(0.0, 1.0))
        angle = rng.uniform(0.0, 2.0 * np.pi)
        point = (float(radius * np.cos(angle)), float(radius * np.sin(angle)))
        if all(
            np.hypot(point[0] - other[0], point[1] - other[1]) >= min_separation
            for other in positions
        ):
            positions.append(point)
    return tuple(positions)


RECEIVER_POSITIONS = sample_receivers()


def target_pulse(
    n_steps,
    t_focus=T_FOCUS,
    t_max=T_MAX,
    sigma_samples=PULSE_SIGMA_SAMPLES,
):
    """Unit-norm single-receiver Gaussian pulse centered at i_0 = round(t_focus * T / t_max)."""
    index = int(round((t_focus / t_max) * n_steps))
    if not 0 <= index < n_steps:
        raise ValueError("Focus time lies outside the recording window")
    if not np.isfinite(sigma_samples) or sigma_samples <= 0:
        raise ValueError("Pulse width must be finite and positive")
    t = np.arange(n_steps, dtype=float)
    pulse = np.exp(-0.5 * ((t - index) / float(sigma_samples)) ** 2)
    return pulse / float(np.linalg.norm(pulse))


def rejection_gap(c_e):
    """Return the rejection gap Delta for tolerance c_E."""
    return GAP_RATIO * float(c_e)


def summarize(rows, metrics):
    """Compute sample mean and standard deviation (ddof=1) grouped by (axis, point, c_E)."""
    groups = {}
    for row in rows:
        key = row["axis"], row["point"], row["c_E"]
        groups.setdefault(key, []).append(row)
    summary = []
    for (axis, point, c_e), group in groups.items():
        if len({row["seed"] for row in group}) != len(group):
            raise ValueError("Duplicate seed in ensemble group")
        group.sort(key=lambda row: row["seed"])
        cell = {"axis": axis, "point": point, "c_E": c_e}
        for metric in metrics:
            values = np.array([row[metric] for row in group])
            cell[metric + "_mean"] = float(values.mean())
            cell[metric + "_sd"] = (
                float(values.std(ddof=1)) if len(values) > 1 and np.ptp(values) else 0.0
            )
        if "gap_bound" in group[0]:
            cell["gap_bound"] = group[0]["gap_bound"]
        summary.append(cell)
    return summary
