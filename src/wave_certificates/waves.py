"""Acoustic material fields and Chebyshev matrix-exponential propagation."""

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.linalg.blas import dgemm, dsyrk
from scipy.special import jv

from .study import (
    BACKGROUND_AMP,
    BACKGROUND_SEED,
    BETA_K,
    BETA_M,
    BUBBLE_RADIUS,
    C_HOM,
    FINEST_GRID,
    LEVELS,
    MAX_LEVEL,
    PULSE_SIGMA_SAMPLES,
    RECEIVER_POSITIONS,
    RHO_HOM,
    SATURATION_GAIN,
    SHELL_INNER_RADIUS,
    SHELL_OUTER_RADIUS,
    TAPER_WIDTH,
    T_FOCUS,
    T_MAX,
    WAVELENGTH_MAX,
    WAVELENGTH_MIN,
    target_pulse,
)


def _background_modes(seed):
    """Sample the six-mode low-wavenumber background u_bg."""
    rng = np.random.default_rng(seed)
    modes = []
    for frequency in (0.9, 1.4, 2.0):
        for _ in range(2):
            modes.append(
                {
                    "angle": float(rng.uniform(0.0, 2.0 * np.pi)),
                    "frequency": float(frequency),
                    "phase": float(rng.uniform(0.0, 2.0 * np.pi)),
                    "amplitude": float(rng.uniform(-1.0, 1.0)),
                }
            )
    return modes


def _microstructure_layers(
    seed,
    n_layers=MAX_LEVEL,
    lam_max=WAVELENGTH_MAX,
    lam_min=WAVELENGTH_MIN,
):
    """Sample the fine-scale microstructure layers (Eq. (G4))."""
    rng = np.random.default_rng(seed)
    wavelengths = np.geomspace(lam_max, lam_min, n_layers)
    layers = []
    for lam in wavelengths:
        phi = float(rng.uniform(0.0, np.pi))
        layers.append(
            {
                "wavelength": float(lam),
                "phi": phi,
                "phi_xy": (
                    float(rng.uniform(0.0, 2.0 * np.pi)),
                    float(rng.uniform(0.0, 2.0 * np.pi)),
                ),
                "theta": float(phi + 0.25 * np.pi + rng.uniform(-0.2, 0.2)),
                "phase": float(rng.uniform(0.0, 2.0 * np.pi)),
            }
        )
    return layers


def _smooth_step(u):
    """Smooth C^inf transition s(u): 0 for u <= 0 and 1 for u >= 1."""
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    mid = (u > 0.0) & (u < 1.0)
    um = u[mid]
    with np.errstate(over="ignore"):
        out[mid] = 0.5 * (1.0 + np.tanh((2.0 * um - 1.0) / (2.0 * um * (1.0 - um))))
    out[u >= 1.0] = 1.0
    return out


def _smooth_window(x, y):
    """Interior window w(r): 0 for r >= r_in and inside each receiver bubble, 1 inside."""
    w = _smooth_step((SHELL_INNER_RADIUS - np.hypot(x, y)) / TAPER_WIDTH)
    for rx, ry in RECEIVER_POSITIONS:
        w = w * _smooth_step((np.hypot(x - rx, y - ry) - BUBBLE_RADIUS) / TAPER_WIDTH)
    return w


def _eval_background(x, y, modes):
    """Evaluate exp(a_bg * tanh(u_bg(r) / sqrt(3)))."""
    total = np.zeros_like(x, dtype=float)
    for mode in modes:
        ang = mode["angle"]
        coord = np.cos(ang) * x + np.sin(ang) * y
        total += mode["amplitude"] * np.cos(
            2.0 * np.pi * mode["frequency"] * coord + mode["phase"]
        )
    return np.exp(BACKGROUND_AMP * np.tanh(total / np.sqrt(len(modes) / 2.0)))


def _eval_microstructure(x, y, layers, level):
    """Evaluate the standardized fine-scale field xi_ell(r) (Eq. (G4))."""
    if level not in LEVELS:
        raise ValueError(f"Unsupported material level: {level}")
    if level == 0:
        return np.zeros_like(x, dtype=float)
    total = np.zeros_like(x, dtype=float)
    for layer in layers[: int(level)]:
        lam = layer["wavelength"]
        c1, s1 = np.cos(layer["phi"]), np.sin(layer["phi"])
        u = (c1 * x + s1 * y) / lam
        v = (-s1 * x + c1 * y) / lam
        px, py = layer["phi_xy"]
        # Rotated sinusoidal checkerboard chi_j (unit variance).
        checker = 2.0 * np.sin(2.0 * np.pi * u + px) * np.sin(2.0 * np.pi * v + py)
        # Oblique harmonic grating psi_j (unit variance).
        theta = layer["theta"]
        grating = np.sqrt(2.0) * np.sin(
            2.0 * np.pi * (np.cos(theta) * x + np.sin(theta) * y) / lam + layer["phase"]
        )
        total += (checker + grating) / np.sqrt(2.0)
    return total / np.sqrt(len(layers))


def material_spec(seed):
    """Construct the shared background and seed-specific microstructure layers for seed s."""
    return {
        "bg_c": _background_modes(BACKGROUND_SEED),
        "bg_rho": _background_modes(BACKGROUND_SEED + 1),
        "m_layers": _microstructure_layers(2 * seed),
        "k_layers": _microstructure_layers(2 * seed + 1),
    }


def _eval_mk(x, y, level, spec):
    """Evaluate m = (rho c^2)^(-1) and k = rho^(-1) at coordinates wrapped to [-1, 1)^2."""
    x = (np.asarray(x, dtype=float) + 1.0) % 2.0 - 1.0
    y = (np.asarray(y, dtype=float) + 1.0) % 2.0 - 1.0
    w = _smooth_window(x, y)
    c_bg = C_HOM * (1.0 + w * (_eval_background(x, y, spec["bg_c"]) - 1.0))
    rho_bg = RHO_HOM * (1.0 + w * (_eval_background(x, y, spec["bg_rho"]) - 1.0))
    m_bg = 1.0 / (rho_bg * c_bg * c_bg)
    k_bg = 1.0 / rho_bg

    eta_m = (
        BETA_M
        * w
        * np.tanh(SATURATION_GAIN * _eval_microstructure(x, y, spec["m_layers"], level))
    )
    eta_k = (
        BETA_K
        * w
        * np.tanh(SATURATION_GAIN * _eval_microstructure(x, y, spec["k_layers"], level))
    )
    return m_bg * (1.0 + eta_m), k_bg * np.exp(eta_k)


def velocity_shell_masks(
    width,
    inner_radius=SHELL_INNER_RADIUS,
    outer_radius=SHELL_OUTER_RADIUS,
):
    """Boolean masks (mask_vx, mask_vy) for the staggered exterior source shell P_b."""
    yy, xx = np.mgrid[:width, :width]
    inner_cut = (width * inner_radius / 2 - 0.5) ** 2
    outer_cut = (width * outer_radius / 2 - 0.5) ** 2
    masks = []
    for ox, oy in ((0.5, 0.0), (0.0, 0.5)):
        r2 = (xx + ox - width / 2) ** 2 + (yy + oy - width / 2) ** 2
        masks.append((r2 >= inner_cut) & (r2 <= outer_cut))
    return tuple(masks)


def receiver_indices(width, receivers=RECEIVER_POSITIONS):
    """Snap physical receiver coordinates (x, y) to nearest grid indices (iy, ix)."""
    return tuple(
        (int(round((ry + 1.0) * width / 2.0)), int(round((rx + 1.0) * width / 2.0)))
        for rx, ry in receivers
    )


def _estimate_hamiltonian_norm(
    inv_root_m,
    root_kx,
    root_ky,
    dx,
    dy,
    div_x,
    div_y,
    *,
    steps=25,
    safety=1.05,
):
    """Estimate ||H|| * dx via Lanczos on the pressure block of H^2 with a safety factor.

    Capped by the analytical bound sqrt(2) * pi * max(k^{1/2}) * max(m^{-1/2});
    callers check discrete energy conservation against the Chebyshev expansion.
    """
    n = inv_root_m.shape[0]
    global_bound = float(
        np.sqrt(2) * np.pi * max(root_kx.max(), root_ky.max()) * inv_root_m.max()
    )
    if (
        inv_root_m.max() <= 1.005 * inv_root_m.min()
        and max(root_kx.max(), root_ky.max())
        <= 1.005 * min(root_kx.min(), root_ky.min())
    ):
        return global_bound

    rng = np.random.default_rng(0)
    checker = np.ones((n, n))
    checker[1::2, ::2] = -1.0
    checker[::2, 1::2] = -1.0
    local_speed = inv_root_m * np.sqrt(0.5 * (root_kx * root_kx + root_ky * root_ky))
    q = (local_speed * local_speed) * (checker + 0.1 * rng.standard_normal((n, n)))
    q /= np.linalg.norm(q)
    q_prev = np.zeros_like(q)
    beta = 0.0
    alphas, betas = [], []
    for _ in range(steps):
        ps = rfft2(inv_root_m * q, workers=1)
        gx = irfft2(dx * ps, s=(n, n), workers=1, overwrite_x=True) * root_kx
        gy = irfft2(dy * ps, s=(n, n), workers=1, overwrite_x=True) * root_ky
        div = div_x * rfft2(root_kx * gx, workers=1) + div_y * rfft2(
            root_ky * gy, workers=1
        )
        w = -irfft2(div, s=(n, n), workers=1, overwrite_x=True) * inv_root_m
        a = float(np.vdot(q, w))
        alphas.append(a)
        w -= a * q + beta * q_prev
        beta = float(np.linalg.norm(w))
        if beta <= 1e-12 * max(abs(a), 1.0):
            break
        betas.append(beta)
        q_prev, q = q, w / beta

    diag = np.array(alphas, dtype=float)
    off = np.array(betas[: len(alphas) - 1], dtype=float)
    lam_max = (
        float(diag[0])
        if len(diag) == 1
        else float(eigh_tridiagonal(diag, off, eigvals_only=True)[-1])
    )
    return min(global_bound, safety * float(np.sqrt(max(0.0, lam_max))))


def staggered_symbols(width):
    """Fourier multipliers (dx = 1) for the periodic staggered gradient T (Eq. (156))."""
    qy = 2 * np.pi * np.fft.fftfreq(width)
    qx = 2 * np.pi * np.fft.rfftfreq(width)
    dx = 1j * qx * np.exp(0.5j * qx)
    dy = 1j * qy * np.exp(0.5j * qy)
    dx[-1] = dy[width // 2] = -np.pi
    return dx, dy


def bessel_tail_bound(degree, max_arg):
    """Uniform bound on 2 * sum_{k > degree} |J_k(x)| for 0 <= x <= max_arg."""
    if max_arg == 0:
        return 0.0
    k = degree + 1
    if k <= max_arg:
        return float("inf")
    decay = np.arccosh(k / max_arg)
    exponent = np.sqrt(k * k - max_arg * max_arg) - k * decay
    return float(2 * np.exp(exponent) / (-np.expm1(-decay)))


def material_fields(width, level, spec, *, include_speed=True, include_density=False):
    """Sample staggered m = (rho c^2)^(-1) and k = rho^(-1) on a width x width grid."""
    yy, xx = np.mgrid[:width, :width]
    xx = (2 * xx - width) / width
    yy = (2 * yy - width) / width
    m_p, k_p = _eval_mk(xx, yy, level, spec)
    _, kx = _eval_mk(xx + 1 / width, yy, level, spec)
    _, ky = _eval_mk(xx, yy + 1 / width, level, spec)
    fields = {
        "shell_masks": velocity_shell_masks(width),
        "m": m_p,
        "kx": kx,
        "ky": ky,
    }
    if include_speed:
        fields["speed"] = np.sqrt(k_p / m_p)
    if include_density:
        fields["rho"] = 1.0 / k_p
    return fields


def generate_source(
    fields,
    t_focus=T_FOCUS,
    tolerance=2e-13,
    *,
    n_steps=None,
    t_max=T_MAX,
    sigma_samples=PULSE_SIGMA_SAMPLES,
):
    """Compute the unit-norm time-reversed velocity source b_0 = (vx, vy) on P_b."""
    n = fields["m"].shape[0]
    if n_steps is None:
        n_steps = n
    mask_vx, mask_vy = fields["shell_masks"]
    dx, dy = staggered_symbols(n)
    dy = dy[:, None]
    div_x, div_y = -dx.conj(), -dy.conj()
    root_kx, root_ky = np.sqrt(fields["kx"]), np.sqrt(fields["ky"])
    inv_root_m = 1 / np.sqrt(fields["m"])
    alpha = _estimate_hamiltonian_norm(
        inv_root_m, root_kx, root_ky, dx, dy, div_x, div_y
    )

    pulse = target_pulse(n_steps, t_focus, t_max, sigma_samples)
    active = np.flatnonzero(np.abs(pulse) > 1e-16)
    dt_lattice = t_max * n / (2 * n_steps)
    arguments = alpha * (active * dt_lattice)
    max_arg = float(arguments[-1])
    degree = max(1, int(np.ceil(max_arg)))
    while bessel_tail_bound(degree, max_arg) > tolerance:
        degree += 1
    orders = np.arange(degree + 1)
    check_weights = 2 * jv(orders, max_arg)
    check_weights[0] *= 0.5
    weights = (2 * jv(orders[:, None], arguments[None, :])) @ pulse[active]
    weights[0] *= 0.5

    rec_idx = receiver_indices(n)
    pressure = np.zeros((n, n))
    amplitude = 1.0 / np.sqrt(len(rec_idx))
    for pt in rec_idx:
        pressure[pt] = amplitude
    p_spec = rfft2(inv_root_m * pressure, workers=1)
    vx = irfft2(dx * p_spec, s=(n, n), workers=1, overwrite_x=True) * root_kx * (1 / alpha)
    vy = irfft2(dy * p_spec, s=(n, n), workers=1, overwrite_x=True) * root_ky * (1 / alpha)
    check_p = check_weights[0] * pressure
    check_vx, check_vy = check_weights[1] * vx, check_weights[1] * vy
    out_vx, out_vy = weights[1] * vx, weights[1] * vy
    factor_adj = 2 / alpha
    for k in range(2, degree + 1, 2):
        div = div_x * rfft2(root_kx * vx, workers=1) + div_y * rfft2(
            root_ky * vy, workers=1
        )
        pressure += (
            irfft2(div, s=(n, n), workers=1, overwrite_x=True) * inv_root_m * factor_adj
        )
        check_p += check_weights[k] * pressure
        if k < degree:
            p_spec = rfft2(inv_root_m * pressure, workers=1)
            vx += (
                irfft2(dx * p_spec, s=(n, n), workers=1, overwrite_x=True)
                * root_kx
                * factor_adj
            )
            vy += (
                irfft2(dy * p_spec, s=(n, n), workers=1, overwrite_x=True)
                * root_ky
                * factor_adj
            )
            check_vx += check_weights[k + 1] * vx
            check_vy += check_weights[k + 1] * vy
            out_vx += weights[k + 1] * vx
            out_vy += weights[k + 1] * vy

    total_energy = float(
        np.vdot(check_p, check_p)
        + np.vdot(check_vx, check_vx)
        + np.vdot(check_vy, check_vy)
    )
    if abs(total_energy - 1) > 2e-10:
        raise ArithmeticError("Adjoint source propagation failed energy check")
    vx_shell = np.where(mask_vx, out_vx, 0.0)
    vy_shell = np.where(mask_vy, out_vy, 0.0)
    norm = float(np.sqrt(np.vdot(vx_shell, vx_shell) + np.vdot(vy_shell, vy_shell)))
    if norm == 0 or not np.isfinite(norm):
        raise ArithmeticError("Projected exterior velocity source has invalid norm")
    return vx_shell / norm, vy_shell / norm


def propagate(
    fields,
    n_steps=FINEST_GRID,
    tolerance=2e-13,
    *,
    t_max=T_MAX,
    snapshot_indices=None,
    source=None,
):
    """Propagate via Chebyshev expansion over t in [0, t_max) with n_steps samples.

    If ``source`` is given as ``(vx, vy)``, runs forward propagation and returns
    energy-weighted receiver pressure traces of shape ``(n_steps, n_rec)`` (or
    ``(traces, snapshots)`` when ``snapshot_indices`` is provided).

    Otherwise, runs ``n_rec`` adjoint propagations from unit pressure impulses at
    the receivers, projects onto the exterior velocity shell ``P_b``, and returns
    a square factor ``G_iso`` of shape ``(n_rec * n_steps, n_rec * n_steps)``
    satisfying ``G_iso @ G_iso.T = G_bar @ G_bar.T`` with rows stacked by receiver.
    """
    n = fields["m"].shape[0]
    if snapshot_indices is not None:
        snapshot_indices = np.asarray(snapshot_indices)
        if (
            snapshot_indices.ndim != 1
            or snapshot_indices.size == 0
            or not np.issubdtype(snapshot_indices.dtype, np.integer)
            or np.any(snapshot_indices < 0)
            or np.any(snapshot_indices >= n_steps)
        ):
            raise ValueError("Snapshot indices must select valid time samples")

    dt_lattice = t_max * n / (2 * n_steps)
    lattice_times = np.arange(n_steps) * dt_lattice
    dx, dy = staggered_symbols(n)
    dy = dy[:, None]
    div_x, div_y = -dx.conj(), -dy.conj()
    root_kx, root_ky = np.sqrt(fields["kx"]), np.sqrt(fields["ky"])
    inv_root_m = 1 / np.sqrt(fields["m"])
    rec_idx = receiver_indices(n)
    n_rec = len(rec_idx)
    alpha = _estimate_hamiltonian_norm(
        inv_root_m, root_kx, root_ky, dx, dy, div_x, div_y
    )
    arguments = alpha * lattice_times
    degree = max(1, int(np.ceil(arguments[-1])))
    while bessel_tail_bound(degree, arguments[-1]) > tolerance:
        degree += 1
    orders = np.arange(degree + 1)[:, None]
    final_weights = 2 * jv(orders[:, 0], arguments[-1])
    final_weights[0] *= 0.5

    def gradient(spectrum, symbol, root_k):
        values = irfft2(symbol * spectrum, s=(n, n), workers=1, overwrite_x=True)
        values *= root_k
        return values

    def divergence(vx_field, vy_field):
        div = rfft2(root_kx * vx_field, workers=1)
        div *= div_x
        div += div_y * rfft2(root_ky * vy_field, workers=1)
        return irfft2(div, s=(n, n), workers=1, overwrite_x=True) * inv_root_m

    if source is not None:
        snapshots = None
        if snapshot_indices is not None:
            snapshot_weights = 2 * jv(orders, arguments[None, snapshot_indices])
            snapshot_weights[0] *= 0.5
            snapshots = np.zeros((len(snapshot_indices), n, n))

        if len(source) != 2:
            raise ValueError("Source must be (vx, vy)")
        vx = source[0].copy()
        vy = source[1].copy()
        initial_energy = float(np.vdot(vx, vx) + np.vdot(vy, vy))
        rec_y = np.array([iy for iy, _ in rec_idx])
        rec_x = np.array([ix for _, ix in rec_idx])
        receiver_coeffs = np.zeros((n_rec, degree + 1))
        pressure = -divergence(vx, vy) * (1 / alpha)
        receiver_coeffs[:, 1] = pressure[rec_y, rec_x]
        final_p = final_weights[1] * pressure
        final_x = final_weights[0] * vx
        final_y = final_weights[0] * vy
        if snapshots is not None:
            snapshots += snapshot_weights[1, :, None, None] * pressure
        factor_fwd = -2 / alpha
        for k in range(2, degree + 1, 2):
            p_spec = rfft2(inv_root_m * pressure, workers=1)
            vx += factor_fwd * gradient(p_spec, dx, root_kx)
            vy += factor_fwd * gradient(p_spec, dy, root_ky)
            wk = final_weights[k]
            final_x += wk * vx
            final_y += wk * vy
            if k < degree:
                pressure += factor_fwd * divergence(vx, vy)
                receiver_coeffs[:, k + 1] = pressure[rec_y, rec_x]
                final_p += final_weights[k + 1] * pressure
                if snapshots is not None:
                    snapshots += snapshot_weights[k + 1, :, None, None] * pressure

        traces = np.empty((n_steps, n_rec))
        for first in range(0, n_steps, 128):
            last = min(first + 128, n_steps)
            coefficients = 2 * jv(orders, arguments[None, first:last])
            coefficients[0] *= 0.5
            traces[first:last] = (receiver_coeffs @ coefficients).T
        energy = (
            np.vdot(final_p, final_p)
            + np.vdot(final_x, final_x)
            + np.vdot(final_y, final_y)
        )
        if not np.isfinite(traces).all() or abs(energy - initial_energy) > 2e-10 * max(
            1.0, initial_energy
        ):
            raise ArithmeticError("Forward propagation failed energy check")
        if snapshots is not None:
            if not np.isfinite(snapshots).all():
                raise ArithmeticError("Nonfinite wavefield snapshots")
            return traces, snapshots
        return traces

    # Assemble (G_bar G_bar^T)_{(a, i), (b, j)} = <P_b U(-t_i) e_{p, a}, P_b U(-t_j) e_{p, b}>.
    mask_vx, mask_vy = fields["shell_masks"]
    n_vx, n_vy = int(mask_vx.sum()), int(mask_vy.sum())
    batch = 128
    factor_adj = 2 / alpha

    g_vx_blocks, g_vy_blocks = [], []
    buf_vx = np.empty((batch, n_vx), order="F")
    buf_vy = np.empty((batch, n_vy), order="F")

    for pt in rec_idx:
        g_vx = np.zeros((n_steps, n_vx), order="F")
        g_vy = np.zeros((n_steps, n_vy), order="F")
        orders_v = []

        def flush_v():
            if not orders_v:
                return
            count = len(orders_v)
            coeffs_t = np.asfortranarray(
                (2 * jv(np.array(orders_v)[:, None], arguments[None, :])).T
            )
            if n_vx:
                dgemm(1.0, coeffs_t, buf_vx[:count], beta=1.0, c=g_vx, overwrite_c=True)
            if n_vy:
                dgemm(1.0, coeffs_t, buf_vy[:count], beta=1.0, c=g_vy, overwrite_c=True)
            orders_v.clear()

        def record_v(order, vx_field, vy_field):
            idx = len(orders_v)
            if n_vx:
                buf_vx[idx] = vx_field[mask_vx]
            if n_vy:
                buf_vy[idx] = vy_field[mask_vy]
            orders_v.append(order)
            if len(orders_v) == batch:
                flush_v()

        pressure = np.zeros((n, n))
        pressure[pt] = 1.0
        p_spec = rfft2(inv_root_m * pressure, workers=1)
        vx = gradient(p_spec, dx, root_kx) * (1 / alpha)
        vy = gradient(p_spec, dy, root_ky) * (1 / alpha)
        record_v(1, vx, vy)
        final_p = final_weights[0] * pressure
        final_x = final_weights[1] * vx
        final_y = final_weights[1] * vy
        for k in range(2, degree + 1, 2):
            pressure += factor_adj * divergence(vx, vy)
            final_p += final_weights[k] * pressure
            if k < degree:
                p_spec = rfft2(inv_root_m * pressure, workers=1)
                vx += factor_adj * gradient(p_spec, dx, root_kx)
                vy += factor_adj * gradient(p_spec, dy, root_ky)
                record_v(k + 1, vx, vy)
                final_x += final_weights[k + 1] * vx
                final_y += final_weights[k + 1] * vy

        flush_v()
        energy = (
            np.vdot(final_p, final_p)
            + np.vdot(final_x, final_x)
            + np.vdot(final_y, final_y)
        )
        if abs(energy - 1) > 2e-10:
            raise ArithmeticError("Adjoint propagation failed energy check")
        g_vx_blocks.append(g_vx)
        g_vy_blocks.append(g_vy)

    del buf_vx, buf_vy

    gram = np.zeros((n_rec * n_steps, n_rec * n_steps), order="F")
    for a in range(n_rec):
        row_slice = slice(a * n_steps, (a + 1) * n_steps)
        for b in range(a, n_rec):
            col_slice = slice(b * n_steps, (b + 1) * n_steps)
            block = np.zeros((n_steps, n_steps), order="F")
            if a == b:
                if n_vx:
                    block += np.triu(dsyrk(1.0, g_vx_blocks[a], lower=0))
                if n_vy:
                    block += np.triu(dsyrk(1.0, g_vy_blocks[a], lower=0))
            else:
                if n_vx:
                    block += dgemm(1.0, g_vx_blocks[a], g_vx_blocks[b], trans_b=1)
                if n_vy:
                    block += dgemm(1.0, g_vy_blocks[a], g_vy_blocks[b], trans_b=1)
            gram[row_slice, col_slice] = block
    del g_vx_blocks, g_vy_blocks

    # eigh reads the upper triangle assembled above.
    eigvals, eigvecs = eigh(gram, lower=False, check_finite=True)
    order = np.argsort(eigvals)[::-1]
    g_iso = eigvecs[:, order] * np.sqrt(np.maximum(0.0, eigvals[order]))[None, :]
    if not np.isfinite(g_iso).all():
        raise ArithmeticError("Nonfinite reduced operator")
    return np.ascontiguousarray(g_iso)
