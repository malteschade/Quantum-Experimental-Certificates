"""Reorthogonalized Lanczos iteration and geometric bisection for CMS thresholds."""

import numpy as np

from .exact_cms import cms_endpoints, rational
from .study import BISECTION_REL_TOL, EPS_OPT, STOP_FACTOR


def _baseline_threshold(transfer, input_norm, c_e):
    """Return the baseline threshold lambda_1 = sqrt(c_E) * ||x_tilde_0|| / ||b_tilde_0||, rounded down."""
    squared = rational(c_e) * (rational(transfer) / rational(input_norm)) ** 2
    threshold = float(np.sqrt(c_e) * transfer / input_norm)
    while rational(threshold) ** 2 > squared:
        threshold = float(np.nextafter(threshold, 0.0))
    if threshold <= 0:
        raise FloatingPointError("Baseline threshold is below the float64 range")
    return threshold


def _refine_bracket(
    a_coeffs,
    b_coeffs,
    transfer,
    input_norm,
    alpha,
    c_e,
    lo,
    hi,
    hi_rejected,
    epsilon_opt,
    stop_factor,
    rel_tol,
):
    """Refine [lo, hi] by geometric bisection; stop once stop_factor * lo is rejected."""
    tol_q = rational(c_e)
    if lo >= hi:
        return lo, hi, hi_rejected, True

    if not hi_rejected:
        lower_hi, upper_hi = cms_endpoints(
            a_coeffs, b_coeffs, hi, transfer, epsilon_opt, input_norm=input_norm
        )
        if upper_hi <= tol_q:
            return hi, hi, False, True
        if lower_hi > tol_q:
            hi_rejected = True

    cert_lo = lo
    search_hi = hi
    rej_hi = hi
    rej_flag = hi_rejected
    while search_hi > cert_lo * (1.0 + rel_tol):
        mid = float(np.sqrt(cert_lo * search_hi))
        if mid <= cert_lo or mid >= search_hi:
            break
        lower, upper = cms_endpoints(
            a_coeffs, b_coeffs, mid, transfer, epsilon_opt, input_norm=input_norm
        )
        if upper <= tol_q:
            cert_lo = mid
        else:
            search_hi = mid
            if lower > tol_q:
                rej_hi = mid
                rej_flag = True

    target = stop_factor * cert_lo
    if target >= alpha or (rej_flag and target >= rej_hi):
        return cert_lo, rej_hi, rej_flag, True
    lower_t, _ = cms_endpoints(
        a_coeffs, b_coeffs, target, transfer, epsilon_opt, input_norm=input_norm
    )
    if lower_t > tol_q:
        return cert_lo, target, True, True
    return cert_lo, rej_hi, rej_flag, False


def certify(
    forward,
    adjoint,
    datum,
    input_norm,
    alpha,
    tolerances,
    epsilon_opt=EPS_OPT,
    stop_factor=STOP_FACTOR,
    rel_tol=BISECTION_REL_TOL,
):
    """Return the certified threshold lambda_hat_k and acquisition counts per tolerance c_E.

    Lanczos vectors are computed in floating point; the scalar CMS bounds enclose
    only the computed coefficients, not acquisition or floating-point vector errors.
    """
    transfer = float(np.linalg.norm(datum))
    if not np.isfinite(transfer) or transfer == 0:
        raise ValueError("A finite nonzero datum is required")
    if not np.isfinite(alpha) or alpha <= 0 or input_norm <= 0:
        raise ValueError("Require positive normalization and input norm")
    if not np.isfinite(stop_factor) or stop_factor <= 1.0:
        raise ValueError("Require finite stop_factor > 1")
    if not np.isfinite(rel_tol) or rel_tol <= 0.0:
        raise ValueError("Require finite rel_tol > 0")
    if any(not 0 < epsilon_opt < c / 2 or not 0 < c < 1 for c in tolerances):
        raise ValueError("Require 0 < epsilon_opt < c_E / 2 and 0 < c_E < 1")

    baselines = {c: _baseline_threshold(transfer, input_norm, c) for c in tolerances}
    state = {
        c: {
            "threshold": baselines[c],
            "upper_bracket": float(alpha),
            "upper_rejected": False,
            "resolved": False,
            "k": 1,
            "forward_calls": 1,
            "adjoint_calls": 0,
        }
        for c in tolerances
    }
    a_coeffs, b_coeffs = [], []
    q = datum / transfer
    q_prev = np.zeros_like(datum)
    b_prev = 0.0
    basis = [q]
    roundtrips = 0
    checkpoint = 2
    scale = None
    limit = len(datum)

    def evaluate():
        k = len(a_coeffs) + 1
        for c, entry in state.items():
            if entry["resolved"] or entry["k"] == k:
                continue
            threshold, upper_bracket, upper_rejected, resolved = _refine_bracket(
                a_coeffs,
                b_coeffs,
                transfer,
                input_norm,
                alpha,
                c,
                entry["threshold"],
                entry["upper_bracket"],
                entry["upper_rejected"],
                epsilon_opt,
                stop_factor,
                rel_tol,
            )
            entry.update(
                threshold=threshold,
                upper_bracket=upper_bracket,
                upper_rejected=upper_rejected,
                resolved=resolved,
                k=k,
                forward_calls=1 + roundtrips,
                adjoint_calls=roundtrips,
            )

    while not all(entry["resolved"] for entry in state.values()):
        if len(a_coeffs) + 1 >= limit:
            break
        z = forward(adjoint(q))
        roundtrips += 1
        if scale is None:
            scale = float(np.linalg.norm(z))
        a_j = float(np.einsum("i,i->", q, z, optimize=False))
        residual = z - a_j * q - b_prev * q_prev
        # Two-pass classical Gram-Schmidt reorthogonalization in ran(P_x).
        for _ in range(2):
            for vec in basis:
                residual -= float(np.einsum("i,i->", vec, residual, optimize=False)) * vec
        b_j = float(np.linalg.norm(residual))
        if not np.isfinite(b_j):
            raise FloatingPointError("Nonfinite Lanczos residual")
        # On numerical near-breakdown, keep the conservative pre-breakdown prefix.
        if b_j <= 2e-12 * max(scale, 1e-300):
            break
        a_coeffs.append(a_j)
        b_coeffs.append(b_j)
        q_prev, q, b_prev = q, residual / b_j, b_j
        basis.append(q)
        if len(a_coeffs) + 1 == checkpoint:
            evaluate()
            checkpoint *= 2

    evaluate()
    results = []
    for c, entry in state.items():
        # Count any terminal roundtrip that terminated at near-breakdown.
        forward_calls = entry["forward_calls"] if entry["resolved"] else 1 + roundtrips
        adjoint_calls = entry["adjoint_calls"] if entry["resolved"] else roundtrips
        results.append(
            {
                "c_E": c,
                "threshold": entry["threshold"],
                "k": entry["k"],
                "forward_calls": forward_calls,
                "adjoint_calls": adjoint_calls,
                "ratio": float(alpha / entry["threshold"]),
                "baseline_ratio": float(alpha / baselines[c]),
            }
        )
    return results
