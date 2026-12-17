"""Outward-rounded dyadic interval enclosures for Gauss-Radau CMS bounds.

Floating-point inputs are interpreted as their exact binary rational values.
Eigenvalue counts, Gauss-Radau matrix entries, cutoff weights, and cumulative
spectral weights are enclosed in outward-rounded dyadic integer arithmetic
using 1x1/2x2 Bunch-Kaufman Sylvester inertia, residual bounds for the shifted
tridiagonal solve, and the subspace Davis-Kahan projector theorem.
"""

from fractions import Fraction
from math import isqrt, lcm

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .study import EPS_OPT


def rational(value):
    return value if isinstance(value, Fraction) else Fraction(value)


def _isqrt_ceil(n):
    return 0 if n <= 0 else isqrt(n - 1) + 1


def _iv_from_frac(value, precision):
    """Outward-rounded dyadic interval [lo / 2^P, hi / 2^P] enclosing value."""
    num, den = value.numerator, value.denominator
    return (num << precision) // den, -(((-num) << precision) // den)


def _iv_add(x, y):
    return x[0] + y[0], x[1] + y[1]


def _iv_sub(x, y):
    return x[0] - y[1], x[1] - y[0]


def _iv_neg(x):
    return -x[1], -x[0]


def _iv_mul(x, y, precision):
    a, b = x
    c, d = y
    p1, p2, p3, p4 = a * c, a * d, b * c, b * d
    return min(p1, p2, p3, p4) >> precision, -((-max(p1, p2, p3, p4)) >> precision)


def _iv_mul_point(iv, pt, precision):
    """Outward-rounded product of interval iv with exact dyadic point pt / 2^P."""
    if pt >= 0:
        return (iv[0] * pt) >> precision, -((-(iv[1] * pt)) >> precision)
    return (iv[1] * pt) >> precision, -((-(iv[0] * pt)) >> precision)


def _iv_sq(x, precision):
    a, b = x
    if a >= 0:
        return (a * a) >> precision, -((-(b * b)) >> precision)
    if b <= 0:
        return (b * b) >> precision, -((-(a * a)) >> precision)
    return 0, -((-max(a * a, b * b)) >> precision)


def _iv_div_pos(x, y, precision):
    a, b = x
    c, d = y
    if c <= 0:
        raise ValueError("Require strictly positive divisor interval")
    if a >= 0:
        return (a << precision) // d, -(((-b) << precision) // c)
    if b <= 0:
        return (a << precision) // c, -(((-b) << precision) // d)
    return (a << precision) // c, -(((-b) << precision) // c)


def _tridiag_count_below_iv(d_iv, b_iv, b2_iv, z_iv, precision):
    """Certified count of eigenvalues of tridiag(d, b) strictly below z_iv.

    Uses 1x1 and 2x2 Bunch-Kaufman symmetric pivoting so exact zero
    intermediate pivots never cause breakdown. Returns None only if a final
    or unpivotable pivot interval straddles zero.
    """
    n = len(d_iv)
    count = 0
    i = 0
    pivot = _iv_sub(d_iv[0], z_iv)
    while i < n:
        straddles = pivot[0] <= 0 <= pivot[1]
        if i + 1 < n and (straddles or min(abs(pivot[0]), abs(pivot[1])) * 2 < b_iv[i][0]):
            d_next = _iv_sub(d_iv[i + 1], z_iv)
            det2 = _iv_sub(_iv_mul(pivot, d_next, precision), b2_iv[i])
            if det2[1] < 0:
                # 2x2 symmetric block with det < 0 has 1 negative and 1 positive eigenvalue.
                count += 1
                if i + 2 < n:
                    ratio = _iv_div_pos(_iv_neg(pivot), _iv_neg(det2), precision)
                    schur = _iv_mul(b2_iv[i + 1], ratio, precision)
                    pivot = _iv_sub(_iv_sub(d_iv[i + 2], z_iv), schur)
                i += 2
                continue
        if straddles:
            return None
        if pivot[1] < 0:
            count += 1
        if i + 1 < n:
            if pivot[0] > 0:
                ratio = _iv_div_pos(b2_iv[i], pivot, precision)
            else:
                ratio = _iv_neg(_iv_div_pos(b2_iv[i], _iv_neg(pivot), precision))
            pivot = _iv_sub(_iv_sub(d_iv[i + 1], z_iv), ratio)
        i += 1
    return count


def _is_exact_eigenvalue(a_q, b_q, c_q):
    """Exact integer check whether det(T_m - c I) == 0."""
    den = c_q.denominator
    for v in a_q:
        den = lcm(den, v.denominator)
    for v in b_q[:-1]:
        den = lcm(den, v.denominator)
    d_int = [int((v - c_q) * den) for v in a_q]
    b2_int = [int(v * den) ** 2 for v in b_q[:-1]]
    prev, curr = 1, d_int[0]
    for j in range(1, len(d_int)):
        prev, curr = curr, d_int[j] * curr - b2_int[j - 1] * prev
    return curr == 0


def _solve_tridiag_dyadic(diag, off, rhs, precision, *, allow_singular=False):
    """Unverified O(n) partial-pivoting tridiagonal solve in scaled integers (scale 2^P)."""
    n = len(diag)
    d = list(diag)
    sub = list(off)
    sup = list(off)
    sup2 = [0] * max(0, n - 2)
    y = list(rhs)

    for i in range(n - 1):
        if abs(sub[i]) > abs(d[i]):
            d[i], sub[i] = sub[i], d[i]
            sup[i], d[i + 1] = d[i + 1], sup[i]
            if i + 2 < n:
                sup2[i], sup[i + 1] = sup[i + 1], sup2[i]
            y[i], y[i + 1] = y[i + 1], y[i]
        piv = d[i]
        if piv == 0:
            if not allow_singular:
                return None
            piv = 1
            d[i] = 1
        mult = (sub[i] << precision) // piv
        d[i + 1] -= (mult * sup[i]) >> precision
        if i + 2 < n:
            sup[i + 1] -= (mult * sup2[i]) >> precision
        y[i + 1] -= (mult * y[i]) >> precision

    x = [0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        if i + 1 < n:
            s -= (sup[i] * x[i + 1]) >> precision
        if i + 2 < n:
            s -= (sup2[i] * x[i + 2]) >> precision
        piv = d[i]
        if piv == 0:
            if not allow_singular:
                return None
            piv = 1
        x[i] = (s << precision) // piv
    return x


def _certify_linear_solve(d_iv, b_iv, c_iv, z_int, precision):
    """Certified upper bound (scaled by 2^P) on ||(T_m - c I) z - e_{m-1}||_2."""
    m = len(d_iv)
    one = 1 << precision
    res_sq = 0
    for i in range(m):
        acc = _iv_mul_point(_iv_sub(d_iv[i], c_iv), z_int[i], precision)
        if i > 0:
            acc = _iv_add(acc, _iv_mul_point(b_iv[i - 1], z_int[i - 1], precision))
        if i + 1 < m:
            acc = _iv_add(acc, _iv_mul_point(b_iv[i], z_int[i + 1], precision))
        if i == m - 1:
            acc = (acc[0] - one, acc[1] - one)
        rm = max(abs(acc[0]), abs(acc[1]))
        res_sq += rm * rm
    return _isqrt_ceil(res_sq)


def _certify_gap_on_tm(a_iv, b_iv, b2_iv, c_q, precision, evals_hint=None):
    """Certify N_{T_m}(c - sigma) == N_{T_m}(c + sigma) == r.

    Returns (r, sigma_q) when certified, or None if precision/gap cannot separate c.
    """
    c_iv = _iv_from_frac(c_q, precision)
    r = _tridiag_count_below_iv(a_iv, b_iv, b2_iv, c_iv, precision)
    if r is None:
        return None

    candidates = []
    if evals_hint is not None and len(evals_hint):
        gap_f = float(np.min(np.abs(evals_hint - float(c_q))))
        if np.isfinite(gap_f) and gap_f > 0:
            for factor in (0.5, 0.25, 0.0625):
                candidates.append(rational(gap_f * factor))

    scale = max(1, max(max(abs(lo), abs(hi)) for lo, hi in a_iv) >> precision)
    step = Fraction(scale)
    for _ in range(min(precision, 256)):
        candidates.append(step)
        step /= 4

    for sigma in candidates:
        if sigma <= 0:
            continue
        c_lo_iv = _iv_from_frac(c_q - sigma, precision)
        c_hi_iv = _iv_from_frac(c_q + sigma, precision)
        if (
            _tridiag_count_below_iv(a_iv, b_iv, b2_iv, c_lo_iv, precision) == r
            and _tridiag_count_below_iv(a_iv, b_iv, b2_iv, c_hi_iv, precision) == r
        ):
            return r, sigma
    return None


def _certify_degenerate_gap(a_iv, b_iv, b2_iv, c_q, precision, evals_hint=None):
    """For exact eigenvalue c of T_m, certify N_{T_m}(c - sigma) == r and N_{T_m}(c + sigma) == r + 1."""
    candidates = []
    if evals_hint is not None and len(evals_hint) > 1:
        dists = np.sort(np.abs(evals_hint - float(c_q)))
        if dists[1] > 0 and np.isfinite(dists[1]):
            for factor in (0.5, 0.25, 0.0625):
                candidates.append(rational(float(dists[1]) * factor))

    scale = max(1, max(max(abs(lo), abs(hi)) for lo, hi in a_iv) >> precision)
    step = Fraction(scale)
    for _ in range(min(precision, 256)):
        candidates.append(step)
        step /= 4

    for sigma in candidates:
        if sigma <= 0:
            continue
        n_lo = _tridiag_count_below_iv(a_iv, b_iv, b2_iv, _iv_from_frac(c_q - sigma, precision), precision)
        n_hi = _tridiag_count_below_iv(a_iv, b_iv, b2_iv, _iv_from_frac(c_q + sigma, precision), precision)
        if n_lo is not None and n_hi is not None and n_hi == n_lo + 1:
            return n_lo, sigma
    return None


def _gram_matrix_exact(v_cols, precision, *, w_int64=None, w_bits=50):
    """Exact Gram matrix G = V^T V scaled by 2^(2*precision)."""
    q = len(v_cols)
    if w_int64 is not None:
        n = w_int64.shape[0]
        if n <= 4096 and int(np.max(np.abs(w_int64))) <= (1 << w_bits):
            half = w_bits // 2
            w_hi = w_int64 >> half
            w_lo = w_int64 - (w_hi << half)
            h_mat = w_hi.T @ w_hi
            m1 = w_hi.T @ w_lo
            m2 = m1.T
            l_mat = w_lo.T @ w_lo
            shift_extra = 2 * (precision - w_bits)
            gram = [[0] * q for _ in range(q)]
            for j in range(q):
                for k in range(j, q):
                    val = (
                        (int(h_mat[j, k]) << (2 * half))
                        + ((int(m1[j, k]) + int(m2[j, k])) << half)
                        + int(l_mat[j, k])
                    ) << shift_extra
                    gram[j][k] = val
                    gram[k][j] = val
            return gram

    gram = [[0] * q for _ in range(q)]
    for j in range(q):
        vj = v_cols[j]
        gram[j][j] = sum(x * x for x in vj)
        for k in range(j + 1, q):
            vk = v_cols[k]
            dot = sum(x * y for x, y in zip(vj, vk))
            gram[j][k] = dot
            gram[k][j] = dot
    return gram


def _certify_subspace(
    d_iv,
    b_iv,
    c_iv,
    v_cols,
    shifts_int,
    mode,
    precision,
    *,
    sigma_q=None,
    w_int64=None,
    w_bits=50,
):
    """Certify ||P e_0||_2^2 via the exact subspace Davis-Kahan projector theorem.

    mode == "below": P = P_{J < c}, rank q, shifts strictly < c.
    mode == "above": P = P_{J > c}, rank q, shifts strictly > c.
    mode == "point": P = P_{J = c}, rank 1, isolated from rest of spectrum by sigma_q.
    Returns (mass_lo, mass_hi, col_ratios, gram_defect) or None if uncertified.
    """
    n = len(d_iv)
    q = len(v_cols)
    one2 = 1 << (2 * precision)

    gram = _gram_matrix_exact(v_cols, precision, w_int64=w_int64, w_bits=w_bits)
    e1_num = 0
    ef_sq = 0
    for j in range(q):
        row_sum = 0
        for k in range(q):
            diff = abs(gram[j][k] - (one2 if j == k else 0))
            row_sum += diff
            ef_sq += diff * diff
        if row_sum > e1_num:
            e1_num = row_sum
    e_num = min(e1_num, _isqrt_ceil(ef_sq))
    if e_num >= one2:
        return None
    e_frac = Fraction(e_num, one2)

    col_ratios = []
    for j in range(q):
        vj = v_cols[j]
        if mode == "point":
            if sigma_q is None or sigma_q <= 0:
                return None
            res_sq = 0
            for i in range(n):
                acc = _iv_mul_point(_iv_sub(d_iv[i], c_iv), vj[i], precision)
                if i > 0:
                    acc = _iv_add(acc, _iv_mul_point(b_iv[i - 1], vj[i - 1], precision))
                if i + 1 < n:
                    acc = _iv_add(acc, _iv_mul_point(b_iv[i], vj[i + 1], precision))
                rm = max(abs(acc[0]), abs(acc[1]))
                res_sq += rm * rm
            rho_j = Fraction(_isqrt_ceil(res_sq), 1 << precision)
            col_ratios.append(rho_j / sigma_q)
        else:
            th_j = shifts_int[j]
            if mode == "below":
                delta_j = c_iv[0] - th_j
            else:
                delta_j = th_j - c_iv[1]
            if delta_j <= 0:
                return None
            res_sq = 0
            for i in range(n):
                d_sh = (d_iv[i][0] - th_j, d_iv[i][1] - th_j)
                acc = _iv_mul_point(d_sh, vj[i], precision)
                if i > 0:
                    acc = _iv_add(acc, _iv_mul_point(b_iv[i - 1], vj[i - 1], precision))
                if i + 1 < n:
                    acc = _iv_add(acc, _iv_mul_point(b_iv[i], vj[i + 1], precision))
                rm = max(abs(acc[0]), abs(acc[1]))
                res_sq += rm * rm
            rho_j = _isqrt_ceil(res_sq)
            col_ratios.append(Fraction(rho_j, delta_j))

    sum_sq = sum(r * r for r in col_ratios)
    eps_sq = sum_sq / (1 - e_frac)
    if eps_sq == 0:
        eps_p = Fraction(0)
    else:
        num = eps_sq.numerator << (2 * precision)
        den = eps_sq.denominator
        eps_p = Fraction(_isqrt_ceil((num + den - 1) // den), 1 << precision)

    s_num = sum(vj[0] * vj[0] for vj in v_cols)
    s_frac = Fraction(s_num, one2)
    mass_lo = max(Fraction(0), s_frac / (1 + e_frac) - eps_p)
    mass_hi = min(Fraction(1), s_frac / (1 - e_frac) + eps_p)
    return mass_lo, mass_hi, col_ratios, e_frac


def _refine_column(d_mid, b_mid, v_init, th_init, precision, *, steps=2, update_shift=True):
    """Unverified P-bit shifted inverse / Rayleigh quotient iteration for one column."""
    n = len(d_mid)
    v = list(v_init)
    th = th_init
    for _ in range(steps):
        shifted = [di - th for di in d_mid]
        w = _solve_tridiag_dyadic(shifted, b_mid, v, precision, allow_singular=True)
        norm2 = sum(wi * wi for wi in w)
        if norm2 <= 0:
            break
        norm = isqrt(norm2)
        if norm <= 0:
            break
        v = [(wi << precision) // norm for wi in w]
        if update_shift:
            num = 0
            den = 0
            for i in range(n):
                vi = v[i]
                den += vi * vi
                jv = (d_mid[i] * vi) >> precision
                if i > 0:
                    jv += (b_mid[i - 1] * v[i - 1]) >> precision
                if i + 1 < n:
                    jv += (b_mid[i] * v[i + 1]) >> precision
                num += vi * jv
            if den > 0:
                th = (num << precision) // den
    return v, th


def _mgs_dyadic(v_cols, precision):
    """Unverified P-bit modified Gram-Schmidt orthonormalization of a column list."""
    out = []
    for col in v_cols:
        v = list(col)
        for u in out:
            dot = sum(vi * ui for vi, ui in zip(v, u)) >> precision
            v = [vi - ((dot * ui) >> precision) for vi, ui in zip(v, u)]
        norm2 = sum(vi * vi for vi in v)
        norm = isqrt(norm2)
        if norm <= 0:
            return None
        out.append([(vi << precision) // norm for vi in v])
    return out


def _isolate_eigenvalues_iv(d_iv, b_iv, b2_iv, lo_q, hi_q, c_lo, c_hi, precision):
    """Pure certified Sylvester bisection isolating all eigenvalues in (lo_q, hi_q)."""
    def _split(lo, hi, cnt_lo, cnt_hi, depth):
        if cnt_hi == cnt_lo:
            return []
        if cnt_hi == cnt_lo + 1:
            return [(lo, hi)]
        if depth >= precision:
            return None
        mid = (lo + hi) / 2
        c_mid = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(mid, precision), precision)
        if c_mid is None:
            # Perturb slightly off an exact hit on a midpoint.
            mid = (lo + 3 * hi) / 4
            c_mid = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(mid, precision), precision)
            if c_mid is None:
                return None
        left = _split(lo, mid, cnt_lo, c_mid, depth + 1)
        if left is None:
            return None
        right = _split(mid, hi, c_mid, cnt_hi, depth + 1)
        if right is None:
            return None
        return left + right

    return _split(lo_q, hi_q, c_lo, c_hi, 0)


def _gershgorin_bounds(d_iv, b_q, precision):
    """Exact rational strict Gershgorin enclosure [lo, hi] of all eigenvalues."""
    n = len(d_iv)
    one = 1 << precision
    lows, highs = [], []
    for i in range(n):
        rad = Fraction(0)
        if i > 0:
            rad += b_q[i - 1]
        if i + 1 < n:
            rad += b_q[i]
        lows.append(Fraction(d_iv[i][0], one) - rad)
        highs.append(Fraction(d_iv[i][1], one) + rad)
    return min(lows) - Fraction(1), max(highs) + Fraction(1)


def _propose_eigenpairs_float(d_iv, b_q, idx_start, idx_end, precision):
    """Unverified float64 proposal for eigenpairs [idx_start .. idx_end] of tridiag(d, b)."""
    one = 1 << precision
    try:
        d_f = np.array(
            [float(Fraction(lo + hi, 2 * one)) for lo, hi in d_iv],
            dtype=float,
        )
        b_f = np.array([float(v) for v in b_q], dtype=float)
        if not (np.isfinite(d_f).all() and np.isfinite(b_f).all()):
            return None
        evals, evecs = eigh_tridiagonal(
            d_f,
            b_f,
            select="i",
            select_range=(idx_start, idx_end),
        )
        if not (np.isfinite(evals).all() and np.isfinite(evecs).all()):
            return None
        return evals, evecs
    except (OverflowError, ValueError, np.linalg.LinAlgError):
        return None


def _certify_spectral_mass(
    d_iv,
    b_iv,
    b2_iv,
    b_q,
    c_q,
    c_iv,
    idx_start,
    idx_end,
    mode,
    target_width,
    precision,
    *,
    sigma_q=None,
    total_below_lo=None,
):
    """Certify ||P e_0||_2^2 for eigen-indices [idx_start .. idx_end] within target_width."""
    n = len(d_iv)
    q = idx_end - idx_start + 1
    d_mid = [(lo + hi) >> 1 for lo, hi in d_iv]
    b_mid = [(lo + hi) >> 1 for lo, hi in b_iv]
    w_bits = 50
    shift_w = precision - w_bits

    proposal = _propose_eigenpairs_float(d_iv, b_q, idx_start, idx_end, precision)
    v_cols = None
    shifts_int = None

    if proposal is not None:
        evals_f, evecs_f = proposal
        w_int64 = np.rint(evecs_f * float(1 << w_bits)).astype(np.int64)
        v_cols = [
            [int(val) << shift_w for val in w_int64[:, j]]
            for j in range(q)
        ]
        if mode == "point":
            shifts_int = [(c_iv[0] + c_iv[1]) >> 1]
        else:
            shifts_int = [_iv_from_frac(rational(float(ev)), precision)[0] for ev in evals_f]

        cert = _certify_subspace(
            d_iv,
            b_iv,
            c_iv,
            v_cols,
            shifts_int,
            mode,
            precision,
            sigma_q=sigma_q,
            w_int64=w_int64,
            w_bits=w_bits,
        )
        if cert is not None:
            mass_lo, mass_hi, col_ratios, _ = cert
            if mass_hi - mass_lo <= target_width:
                return mass_lo, mass_hi

            # Refine columns whose residual-to-gap ratio exceeds the per-column target.
            col_tol = target_width / (8 * max(1, q))
            refined = list(v_cols)
            new_shifts = list(shifts_int)
            changed = False
            for j in range(q):
                if col_ratios[j] > col_tol:
                    rv, rth = _refine_column(
                        d_mid,
                        b_mid,
                        v_cols[j],
                        shifts_int[j],
                        precision,
                        steps=3,
                        update_shift=(mode != "point"),
                    )
                    refined[j] = rv
                    if mode != "point":
                        new_shifts[j] = rth
                    changed = True
            if changed:
                ortho = _mgs_dyadic(refined, precision) if q > 1 else refined
                if ortho is not None:
                    cert2 = _certify_subspace(
                        d_iv,
                        b_iv,
                        c_iv,
                        ortho,
                        new_shifts,
                        mode,
                        precision,
                        sigma_q=sigma_q,
                    )
                    if cert2 is not None and cert2[1] - cert2[0] <= target_width:
                        return cert2[0], cert2[1]

    # Fallback: isolate eigenvalues via interval inertia bisection and run inverse iteration.
    if mode == "point":
        one = 1 << precision
        seed_v = [one if i == 0 else (one // (i + 2)) for i in range(n)]
        th_c = (c_iv[0] + c_iv[1]) >> 1
        rv, _ = _refine_column(d_mid, b_mid, seed_v, th_c, precision, steps=4, update_shift=False)
        cert = _certify_subspace(
            d_iv, b_iv, c_iv, [rv], [th_c], "point", precision, sigma_q=sigma_q
        )
        if cert is not None and cert[1] - cert[0] <= target_width:
            return cert[0], cert[1]
        return None

    g_lo, g_hi = _gershgorin_bounds(d_iv, b_q, precision)
    if mode == "below":
        hi_sep = c_q - sigma_q
        c_lo_cnt = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(g_lo, precision), precision)
        c_hi_cnt = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(hi_sep, precision), precision)
        if c_lo_cnt != 0 or c_hi_cnt != q:
            return None
        brackets = _isolate_eigenvalues_iv(d_iv, b_iv, b2_iv, g_lo, hi_sep, 0, q, precision)
    else:
        lo_sep = c_q + sigma_q
        c_lo_cnt = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(lo_sep, precision), precision)
        c_hi_cnt = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(g_hi, precision), precision)
        if c_lo_cnt != total_below_lo or c_hi_cnt != n:
            return None
        brackets = _isolate_eigenvalues_iv(d_iv, b_iv, b2_iv, lo_sep, g_hi, c_lo_cnt, n, precision)

    if brackets is None or len(brackets) != q:
        return None

    one = 1 << precision
    ref_cols, ref_shifts = [], []
    for idx_b, (blo, bhi) in enumerate(brackets):
        # Refine bracket slightly if wide, then run shifted inverse iteration.
        for _ in range(24):
            mid = (blo + bhi) / 2
            cnt = _tridiag_count_below_iv(d_iv, b_iv, b2_iv, _iv_from_frac(mid, precision), precision)
            if cnt is None:
                break
            target_idx = idx_b if mode == "below" else total_below_lo + idx_b
            if cnt <= target_idx:
                blo = mid
            else:
                bhi = mid
        th0 = _iv_from_frac((blo + bhi) / 2, precision)[0]
        seed_v = [one // ((i + idx_b) % 7 + 1) for i in range(n)]
        rv, rth = _refine_column(d_mid, b_mid, seed_v, th0, precision, steps=4, update_shift=True)
        ref_cols.append(rv)
        ref_shifts.append(rth)

    ortho = _mgs_dyadic(ref_cols, precision) if q > 1 else ref_cols
    if ortho is None:
        return None
    cert = _certify_subspace(
        d_iv, b_iv, c_iv, ortho, ref_shifts, mode, precision, sigma_q=sigma_q
    )
    if cert is not None and cert[1] - cert[0] <= target_width:
        return cert[0], cert[1]
    return None


def _certified_tridiag_cms(a_q, b_q, c_q, baseline, eps_q):
    """Compute outward-rounded CMS bounds for the Gauss-Radau matrix at cutoff c_q."""
    m = len(a_q)
    evals_tm_hint = None
    try:
        a_f = np.array([float(v) for v in a_q], dtype=float)
        b_tm_f = np.array([float(v) for v in b_q[:-1]], dtype=float)
        if np.isfinite(a_f).all() and np.isfinite(b_tm_f).all():
            evals_tm_hint = eigh_tridiagonal(a_f, b_tm_f, eigvals_only=True)
    except (OverflowError, ValueError, np.linalg.LinAlgError):
        evals_tm_hint = None

    exact_deg = None
    precision = 128
    while precision <= 8192:
        one = 1 << precision
        a_iv = [_iv_from_frac(v, precision) for v in a_q]
        b_iv = [_iv_from_frac(v, precision) for v in b_q]
        b2_iv = [_iv_sq(v, precision) for v in b_iv]
        c_iv = _iv_from_frac(c_q, precision)

        b_tm_iv = b_iv[:-1]
        b2_tm_iv = b2_iv[:-1]

        gap_cert = _certify_gap_on_tm(a_iv, b_tm_iv, b2_tm_iv, c_q, precision, evals_tm_hint)
        if gap_cert is None:
            # Check exact degeneracy det(T_m - c I) == 0 only when separation fails.
            if exact_deg is None:
                exact_deg = _is_exact_eigenvalue(a_q, b_q, c_q)
            if exact_deg:
                deg_cert = _certify_degenerate_gap(
                    a_iv, b_tm_iv, b2_tm_iv, c_q, precision, evals_tm_hint
                )
                if deg_cert is not None:
                    r, sigma_q = deg_cert
                    wc_res = _certify_spectral_mass(
                        a_iv,
                        b_tm_iv,
                        b2_tm_iv,
                        b_q[:-1],
                        c_q,
                        c_iv,
                        r,
                        r,
                        "point",
                        eps_q / 2,
                        precision,
                        sigma_q=sigma_q,
                    )
                    if wc_res is not None:
                        wc_lo, wc_hi = wc_res
                        if r == 0:
                            return Fraction(0), min(baseline, wc_hi)
                        if r == m - 1:
                            return max(Fraction(0), Fraction(1) - wc_hi), min(baseline, Fraction(1))
                        rem_tol = eps_q - (wc_hi - wc_lo)
                        if r <= m - 1 - r:
                            lo_res = _certify_spectral_mass(
                                a_iv,
                                b_tm_iv,
                                b2_tm_iv,
                                b_q[:-1],
                                c_q,
                                c_iv,
                                0,
                                r - 1,
                                "below",
                                rem_tol,
                                precision,
                                sigma_q=sigma_q,
                            )
                            if lo_res is not None:
                                return max(Fraction(0), lo_res[0]), min(baseline, lo_res[1] + wc_hi)
                        else:
                            hi_res = _certify_spectral_mass(
                                a_iv,
                                b_tm_iv,
                                b2_tm_iv,
                                b_q[:-1],
                                c_q,
                                c_iv,
                                r + 1,
                                m - 1,
                                "above",
                                rem_tol,
                                precision,
                                sigma_q=sigma_q,
                                total_below_lo=r + 1,
                            )
                            if hi_res is not None:
                                l_lo = max(Fraction(0), Fraction(1) - wc_hi - hi_res[1])
                                u_hi = min(baseline, Fraction(1) - hi_res[0])
                                return l_lo, u_hi
            precision *= 2
            continue

        r, sigma_q = gap_cert

        # Solve (T_m - c I) z = e_{m-1} in O(m) with partial pivoting and certify residual.
        a_mid = [(lo + hi) >> 1 for lo, hi in a_iv]
        b_tm_mid = [(lo + hi) >> 1 for lo, hi in b_tm_iv]
        c_mid = (c_iv[0] + c_iv[1]) >> 1
        rhs = [0] * m
        rhs[m - 1] = one
        z_int = _solve_tridiag_dyadic([ai - c_mid for ai in a_mid], b_tm_mid, rhs, precision)
        if z_int is None:
            precision *= 2
            continue

        rho_int = _certify_linear_solve(a_iv, b_tm_iv, c_iv, z_int, precision)
        delta_z_q = Fraction(rho_int, one) / sigma_q
        delta_z_hi = _iv_from_frac(delta_z_q, precision)[1]

        # Certified enclosure of d_m = c + b_{m-1}^2 * z_{m-1}.
        zm_iv = (z_int[m - 1] - delta_z_hi, z_int[m - 1] + delta_z_hi)
        dm_iv = _iv_add(c_iv, _iv_mul(b2_iv[m - 1], zm_iv, precision))

        # Certified enclosure of w_c = (b_{m-1}^2 * z_0^2) / (1 + b_{m-1}^2 * ||z||_2^2).
        z0_iv = (z_int[0] - delta_z_hi, z_int[0] + delta_z_hi)
        z_norm_sq = sum(zi * zi for zi in z_int)
        z_norm_lo = max(0, isqrt(z_norm_sq) - delta_z_hi)
        z_norm_hi = _isqrt_ceil(z_norm_sq) + delta_z_hi
        z_norm_iv = (z_norm_lo, z_norm_hi)

        num_wc = _iv_mul(b2_iv[m - 1], _iv_sq(z0_iv, precision), precision)
        den_wc = _iv_add((one, one), _iv_mul(b2_iv[m - 1], _iv_sq(z_norm_iv, precision), precision))
        wc_lo_i, wc_hi_i = _iv_div_pos(num_wc, den_wc, precision)
        wc_lo = Fraction(wc_lo_i, one)
        wc_hi = Fraction(wc_hi_i, one)

        if wc_hi - wc_lo > eps_q / 2:
            precision *= 2
            continue

        # Boundary cases: no subspace certification needed.
        if r == 0:
            return Fraction(0), min(baseline, wc_hi)
        if r == m:
            return max(Fraction(0), Fraction(1) - wc_hi), min(baseline, Fraction(1))

        # Certify the smaller spectral subspace of J_{m+1}(c).
        d_iv = a_iv + [dm_iv]
        rem_tol = eps_q - (wc_hi - wc_lo)
        if r <= m - r:
            res = _certify_spectral_mass(
                d_iv,
                b_iv,
                b2_iv,
                b_q,
                c_q,
                c_iv,
                0,
                r - 1,
                "below",
                rem_tol,
                precision,
                sigma_q=sigma_q,
            )
            if res is not None:
                l_lo = max(Fraction(0), res[0])
                u_hi = min(baseline, res[1] + wc_hi)
                return l_lo, u_hi
        else:
            res = _certify_spectral_mass(
                d_iv,
                b_iv,
                b2_iv,
                b_q,
                c_q,
                c_iv,
                r + 1,
                m,
                "above",
                rem_tol,
                precision,
                sigma_q=sigma_q,
                total_below_lo=r + 1,
            )
            if res is not None:
                l_lo = max(Fraction(0), Fraction(1) - wc_hi - res[1])
                u_hi = min(baseline, Fraction(1) - res[0])
                return l_lo, u_hi

        precision *= 2

    raise ArithmeticError("Certified tridiagonal CMS failed to converge within 8192-bit precision")


def cms_endpoints(
    diagonal,
    off_diagonal,
    threshold,
    transfer,
    epsilon_opt=EPS_OPT,
    *,
    input_norm=1,
):
    """Return certified exact-rational endpoints for the CMS certificate.

    The acquired prefix has len(diagonal)==len(off_diagonal)==k-1.
    Numerical near-breakdown is handled conservatively by keeping the prior prefix.
    """
    a = [rational(v) for v in diagonal]
    b = [rational(v) for v in off_diagonal]
    threshold, transfer = rational(threshold), rational(transfer)
    input_norm, epsilon_opt = rational(input_norm), rational(epsilon_opt)
    if threshold < 0 or transfer <= 0 or input_norm <= 0:
        raise ValueError("Require nonnegative threshold and positive norms")
    if not 0 < epsilon_opt < 1:
        raise ValueError("Require 0 < epsilon_opt < 1")
    if len(b) != len(a) or any(v <= 0 for v in b):
        raise ValueError("Invalid Lanczos transcript")
    baseline = min(Fraction(1), (threshold * input_norm / transfer) ** 2)
    if not a or threshold == 0:
        return Fraction(0), baseline
    cutoff = threshold**2

    lower, upper = _certified_tridiag_cms(a, b, cutoff, baseline, epsilon_opt)
    if not 0 <= lower <= upper <= 1:
        raise ArithmeticError("Lanczos transcript and baseline bound are inconsistent")
    return lower, upper
