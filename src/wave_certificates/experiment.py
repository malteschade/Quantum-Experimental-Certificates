"""Run the certification, projector-discrepancy, and cross-seed experiments."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import shared_memory

import numpy as np

from .acquisition import (
    DenseAcquisition,
    apply_envelope,
    reference_source,
    target_data,
)
from .certification import certify
from .spectral import project, spectrum
from .study import (
    FINEST_GRID,
    GRID_WIDTHS,
    LEVELS,
    MAX_LEVEL,
    RECEIVER_COUNT,
    SEEDS,
    TOLERANCES,
    rejection_gap,
    summarize,
)
from .waves import material_fields, material_spec, propagate


def reduced_operator(seed, width, level, n_steps=FINEST_GRID, *, spec=None):
    """Return the reduced factor G_iso for (seed, width, level)."""
    if spec is None:
        spec = material_spec(seed)
    return propagate(material_fields(width, level, spec, include_speed=False), n_steps)


def run_certificate(data):
    """Certify thresholds for all TOLERANCES from (g_iso, b_0, x_0, x_bar_T, x_tilde_0)."""
    g_iso, b0, _, envelope, datum = data
    op = DenseAcquisition(apply_envelope(g_iso, envelope))
    return certify(
        op.forward,
        op.adjoint,
        datum,
        np.linalg.norm(b0),
        np.linalg.norm(envelope),
        TOLERANCES,
    )


def decision(full_loss, half_loss, c_e):
    """Classify a candidate as 'A' (accept), 'R' (reject), or 'I' (inconclusive)."""
    if full_loss <= c_e:
        return "A"
    return "R" if half_loss >= c_e + rejection_gap(c_e) else "I"


def _projector_metrics(reference_projections, projections, unit, c_e):
    """Evaluate gamma(lambda_hat_k), gamma(lambda_hat_k / 2), and Eqs. (173)-(174)."""
    ref = reference_projections[c_e, "full"]
    reference_loss = float(np.linalg.norm(unit - ref) ** 2)
    if reference_loss > c_e + 2e-12:
        raise ArithmeticError("Target response exceeds its certified tolerance")
    changes = {
        "gamma_" + label: float(
            np.linalg.norm(reference_projections[c_e, label] - proj) ** 2
        )
        for label, proj in projections.items()
    }
    return {
        **changes,
        "gap_bound": float((np.sqrt(c_e + rejection_gap(c_e)) - np.sqrt(c_e)) ** 2),
        "acceptance_bound": float(
            max(0.0, np.sqrt(c_e) - np.sqrt(reference_loss)) ** 2
        ),
    }


def _cost_row(seed, axis, point, cert_entry):
    return {
        "seed": seed,
        "axis": axis,
        "point": point,
        "c_E": cert_entry["c_E"],
        "spectral_ratio": cert_entry["ratio"],
        "baseline_ratio": cert_entry["baseline_ratio"],
        "acquisition_calls": cert_entry["forward_calls"] + cert_entry["adjoint_calls"],
    }


def seed_results(
    seed,
    requested,
    widths=GRID_WIDTHS,
    levels=LEVELS,
    n_steps=FINEST_GRID,
    *,
    skip_level0=False,
):
    """Compute one seed's native and finest-target quantities, reusing its finest run."""
    spec = material_spec(seed)
    finest = widths[-1]
    target = reduced_operator(seed, finest, MAX_LEVEL, n_steps, spec=spec)
    b0_target = reference_source(target)
    finest_data = (target, *target_data(DenseAcquisition(target), b0_target))
    _, _, finest_x0, finest_env, finest_datum = finest_data
    finest_cert = run_certificate(finest_data)
    finest_unit = finest_datum / np.linalg.norm(finest_datum)
    trace = (
        finest_x0.reshape(RECEIVER_COUNT, -1).T.copy()
        if "traces" in requested
        else None
    )

    need_cross = bool(requested.intersection({"seeds", "projectors"}))
    finest_ref = spectrum(apply_envelope(target, finest_env)) if need_cross else None
    finest_ref_proj = (
        {
            (c["c_E"], label): project(finest_ref, finest_unit, c["threshold"] / divisor)
            for c in finest_cert
            for label, divisor in (("full", 1), ("half", 2))
        }
        if need_cross
        else None
    )

    costs, gammas = [], []

    if "certificates" in requested:
        for c in finest_cert:
            costs.append(_cost_row(seed, "resolution", finest, c))
            costs.append(_cost_row(seed, "complexity", MAX_LEVEL, c))
        for width in widths[:-1]:
            g_n = reduced_operator(seed, width, MAX_LEVEL, width, spec=spec)
            native = run_certificate((g_n, *target_data(DenseAcquisition(g_n))))
            for c in native:
                costs.append(_cost_row(seed, "resolution", width, c))

    if "projectors" in requested:
        for c in finest_cert:
            c_e = c["c_E"]
            projections = {
                label: finest_ref_proj[c_e, label] for label in ("full", "half")
            }
            metrics = _projector_metrics(finest_ref_proj, projections, finest_unit, c_e)
            gammas.append(
                {"seed": seed, "axis": "complexity", "point": MAX_LEVEL, "c_E": c_e, **metrics}
            )

    if "certificates" in requested or "projectors" in requested:
        for level in levels[:-1]:
            if skip_level0 and level == 0:
                continue
            g_l = reduced_operator(seed, finest, level, n_steps, spec=spec)
            if "certificates" in requested:
                native = run_certificate((g_l, *target_data(DenseAcquisition(g_l))))
                for c in native:
                    costs.append(_cost_row(seed, "complexity", level, c))
            if "projectors" in requested:
                candidate = spectrum(apply_envelope(g_l, finest_env))
                for c in finest_cert:
                    c_e, cutoff = c["c_E"], c["threshold"]
                    projections = {
                        label: project(candidate, finest_unit, cutoff / divisor)
                        for label, divisor in (("full", 1), ("half", 2))
                    }
                    metrics = _projector_metrics(
                        finest_ref_proj, projections, finest_unit, c_e
                    )
                    gammas.append(
                        {"seed": seed, "axis": "complexity", "point": level, "c_E": c_e, **metrics}
                    )

    bundle = (
        {
            "seed": seed,
            "operator": target,
            "envelope": finest_env,
            "unit": finest_unit,
            "cert": finest_cert,
            "spectrum": finest_ref,
            "ref_proj": finest_ref_proj,
        }
        if need_cross
        else None
    )
    return costs, gammas, bundle, trace


def _evaluate_target_seed(
    target_bundle, shm_name, ops_shape, ordered_seeds, level0_idx, requested
):
    """Evaluate all candidate seeds (and shared level 0) against one target seed."""
    target_seed = target_bundle["seed"]
    envelope = target_bundle["envelope"]
    unit = target_bundle["unit"]
    cert = target_bundle["cert"]
    ref_spec = target_bundle["spectrum"]
    ref_proj = target_bundle["ref_proj"]

    pairs = []
    extra_gammas = []
    per_tol_gammas = {c["c_E"]: [] for c in cert}

    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        ops = np.ndarray(ops_shape, dtype=np.float64, buffer=shm.buf)
        for idx, cand_seed in enumerate(ordered_seeds):
            cand_spec = (
                ref_spec
                if cand_seed == target_seed
                else spectrum(apply_envelope(ops[idx], envelope))
            )
            for c in cert:
                c_e, cutoff = c["c_E"], c["threshold"]
                projections = {
                    label: project(cand_spec, unit, cutoff / divisor)
                    for label, divisor in (("full", 1), ("half", 2))
                }
                if "seeds" in requested:
                    losses = {
                        label: float(np.linalg.norm(unit - proj) ** 2)
                        for label, proj in projections.items()
                    }
                    pairs.append(
                        {
                            "target_seed": target_seed,
                            "candidate_seed": cand_seed,
                            "c_E": c_e,
                            "state": decision(losses["full"], losses["half"], c_e),
                        }
                    )
                if "projectors" in requested:
                    metrics = _projector_metrics(ref_proj, projections, unit, c_e)
                    per_tol_gammas[c_e].append((cand_seed, metrics))

        if level0_idx is not None and "projectors" in requested:
            cand_spec = spectrum(apply_envelope(ops[level0_idx], envelope))
            for c in cert:
                c_e, cutoff = c["c_E"], c["threshold"]
                projections = {
                    label: project(cand_spec, unit, cutoff / divisor)
                    for label, divisor in (("full", 1), ("half", 2))
                }
                metrics = _projector_metrics(ref_proj, projections, unit, c_e)
                extra_gammas.append(
                    {"seed": target_seed, "axis": "complexity", "point": 0, "c_E": c_e, **metrics}
                )
    finally:
        shm.close()

    if "projectors" in requested:
        for c_e, entries in per_tol_gammas.items():
            entries.sort(
                key=lambda item: (
                    item[0] != target_seed,
                    item[1]["gamma_full"],
                    item[1]["gamma_half"],
                )
            )
            for rank, (_, metrics) in enumerate(entries):
                extra_gammas.append(
                    {"seed": target_seed, "axis": "seeds", "point": rank, "c_E": c_e, **metrics}
                )
    return pairs, extra_gammas


def compute(
    requested,
    workers=4,
    seeds=SEEDS,
    *,
    widths=GRID_WIDTHS,
    levels=LEVELS,
    n_steps=FINEST_GRID,
):
    """Compute the requested ensemble studies and return summarized results."""
    finest = widths[-1]
    costs, gammas = [], []
    bundles = {}
    traces = {}

    share_level0 = 0 in levels[:-1] and bool(
        requested.intersection({"certificates", "projectors"})
    )
    g_level0 = None
    if share_level0:
        g_level0 = reduced_operator(seeds[0], finest, 0, n_steps)
        if "certificates" in requested:
            level0_cert = run_certificate(
                (g_level0, *target_data(DenseAcquisition(g_level0)))
            )
            for seed in seeds:
                for c in level0_cert:
                    costs.append(_cost_row(seed, "complexity", 0, c))
        print("Completed shared level 0", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(
                seed_results,
                seed,
                requested,
                widths=widths,
                levels=levels,
                n_steps=n_steps,
                skip_level0=share_level0,
            ): seed
            for seed in seeds
        }
        for finished in as_completed(pending):
            seed_costs, seed_gammas, bundle, trace = finished.result()
            seed = pending[finished]
            costs.extend(seed_costs)
            gammas.extend(seed_gammas)
            if bundle is not None:
                bundles[seed] = bundle
            if trace is not None:
                traces[seed] = trace
            print(f"Completed seed {seed}", flush=True)

        seed_matrix = []
        if bundles and requested.intersection({"seeds", "projectors"}):
            ordered_seeds = sorted(bundles)
            op_shape = bundles[ordered_seeds[0]]["operator"].shape
            need_lvl0_proj = g_level0 is not None and "projectors" in requested
            n_slots = len(ordered_seeds) + (1 if need_lvl0_proj else 0)
            ops_shape = (n_slots, *op_shape)
            shm = shared_memory.SharedMemory(
                create=True,
                size=int(np.prod(ops_shape)) * np.dtype(np.float64).itemsize,
            )
            try:
                shared_ops = np.ndarray(ops_shape, dtype=np.float64, buffer=shm.buf)
                for idx, s in enumerate(ordered_seeds):
                    shared_ops[idx] = bundles[s].pop("operator")
                level0_idx = None
                if need_lvl0_proj:
                    level0_idx = len(ordered_seeds)
                    shared_ops[level0_idx] = g_level0
                g_level0 = None

                cross_jobs = {
                    pool.submit(
                        _evaluate_target_seed,
                        bundles[s],
                        shm.name,
                        ops_shape,
                        ordered_seeds,
                        level0_idx,
                        requested,
                    ): s
                    for s in ordered_seeds
                }
                for finished in as_completed(cross_jobs):
                    pairs, cross_g = finished.result()
                    seed_matrix.extend(pairs)
                    gammas.extend(cross_g)
            finally:
                shm.close()
                shm.unlink()

    trace_array = (
        np.stack([traces[s] for s in sorted(traces)], axis=0) if traces else None
    )
    return (
        summarize(costs, ("spectral_ratio", "baseline_ratio", "acquisition_calls"))
        if costs
        else [],
        summarize(gammas, ("gamma_full", "gamma_half", "acceptance_bound"))
        if gammas
        else [],
        seed_matrix,
        trace_array,
    )
