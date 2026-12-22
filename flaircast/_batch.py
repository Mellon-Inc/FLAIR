"""Batched forecasting: many series per call, with the forecasts of :func:`forecast`.

``forecast`` handles one series and spends most of its time on Python and
NumPy call overhead, not on arithmetic: the matrices are tiny.
``forecast_many`` runs the same pipeline on stacks of series.  Series of
equal length share period selection; series that end up with the same
period and the same number of cycles share every later step, each as one
stacked array operation.

Every series goes through the arithmetic of the single-series helpers, and
its result does not depend on which other series are in the call.  The
forecasts agree with ``forecast`` up to floating-point rounding (the
stacked linear algebra adds in a different order).  A series that needs
one of the rare branches of ``forecast`` (fewer than three points,
infinite values, a near-exact rank-one fit, a cycle with a non-positive
total) is passed to ``forecast`` itself.

Not supported: exogenous variables (use ``forecast``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._constants import (
    _ALPHA_LOG_MAX,
    _ALPHA_LOG_MIN,
    _BC_EXP_CLIP,
    _DIFF_TARGET,
    _EPS,
    _EPS_BOXCOX,
    _EPS_LOG,
    _EPS_SHAPE,
    _EPS_WEIGHT,
    _GRAM_MIN_REL,
    _LEVEL_NOISE_MODE,
    _MAX_COMPLETE,
    _MIN_COMPLETE,
    _MIN_POSITIVE_FOR_BC,
    _N_ALPHAS,
    _PHASE_NOISE_K,
    _SHIFT_GRID,
    _SHIFT_P1,
)
from ._forecast import _interp_nan_1d, _validate_inputs, forecast
from ._frequency import _get_period, _get_periods
from ._level import _BC_GRID, _EPS_LOG_BC, _mp_median
from ._shape import _compute_cross_periods

Float = NDArray[np.floating]
Index = NDArray[np.intp]
Mask = NDArray[np.bool_]

# Elements of the largest work array of a block; keeps a block in the CPU cache.
_BLOCK_ELEMS = 1 << 16
_ALPHAS = np.logspace(_ALPHA_LOG_MIN, _ALPHA_LOG_MAX, _N_ALPHAS)
# Where a leverage is this close to 1, the leave-one-out residual is a ratio
# of rounding errors, so the series is forecast by ``forecast`` itself.
_LOO_MIN_GAP = 1e-6


def _blocks(n_rows: int, elems_per_row: int, budget: int = _BLOCK_ELEMS) -> list[slice]:
    """Row slices such that a block holds about ``budget`` elements."""
    step = max(1, budget // max(elems_per_row, 1))
    return [slice(i, i + step) for i in range(0, n_rows, step)]


def _mv(A: Float, x: Float) -> Float:
    """Stacked matrix @ vector."""
    return np.matmul(A, x[:, :, None])[:, :, 0]  # type: ignore[no-any-return]


def _dot(a: Float, b: Float) -> Float:
    """Stacked inner product, one BLAS ``dot`` per series as in ``np.dot``."""
    return np.matmul(a[:, None, :], b[:, :, None])[:, 0, 0]  # type: ignore[no-any-return]


def _pow_scalar(x: Float, y: float) -> Float:
    """``x ** y`` as Python computes it for a float (libm, not the SIMD loop)."""
    return np.array([math.pow(v, y) for v in x.tolist()])


# ── Period selection (rows of equal length) ────────────────────────────


def _select_period_rows(Y: Float, n: int, period: int, cal: list[int]) -> tuple[Index, bool]:
    """``_select_period`` for every row of ``Y``; also whether candidates existed."""
    B = Y.shape[0]
    candidates = [p for p in cal if p >= 2 and n // p >= _MIN_COMPLETE] if cal else []
    if not candidates:
        if max(period, 1) >= 2 and n // max(period, 1) >= _MIN_COMPLETE:
            candidates = [max(period, 1)]
        else:
            return np.ones(B, dtype=np.intp), False

    T_max = min(n, _MAX_COMPLETE * min(candidates))
    Ysel = Y[:, -T_max:]
    sd = np.std(Ysel, axis=1)
    scaled = sd > 1e-12 * np.max(np.abs(Ysel), axis=1)
    Ysel = Ysel / (sd if scaled.all() else np.where(scaled, sd, 1.0))[:, None]

    rss_null = np.var(Ysel, axis=1) * T_max
    best_bic = np.log(np.maximum(rss_null / T_max, _EPS_LOG)) + np.log(T_max) / T_max
    best_P = np.ones(B, dtype=np.intp)
    for p in candidates:
        nc = T_max // p
        if nc < _MIN_COMPLETE:
            continue
        mat = Ysel[:, -(nc * p) :].reshape(B, nc, p).transpose(0, 2, 1)
        s = np.linalg.svd(mat, compute_uv=False)
        rss1 = np.sum(s[:, 1:] ** 2, axis=1)
        T = nc * p
        bic = np.log(np.maximum(rss1 / T, _EPS_LOG)) + (p + nc - 1) * np.log(T) / T
        better = bic < best_bic
        best_P[better] = p
        best_bic = np.where(better, bic, best_bic)
    return best_P, True


# ── Location shift ─────────────────────────────────────────────────────


def _shift_rows(
    tail: Float, scale: Float, y_min: Float, P: int, nc: int
) -> tuple[Float, Float, Mask]:
    """``_rank1_shift`` on the Gram path.  Returns ``(k, sv, needs_svd)``."""
    B = tail.shape[0]
    grid = np.array(_SHIFT_GRID)
    cand = np.sort(np.maximum(grid[None, :] * scale[:, None] - y_min[:, None], 0.0), axis=1)
    k0 = cand[:, 0]
    A0 = tail.reshape(B, nc, P) + k0[:, None, None]
    if nc >= P:
        gram0 = np.matmul(A0.transpose(0, 2, 1), A0)
        r = A0.sum(axis=1)
        m = nc
    else:
        gram0 = np.matmul(A0, A0.transpose(0, 2, 1))
        r = A0.sum(axis=2)
        m = P
    cross = r[:, :, None] + r[:, None, :]
    q = gram0.shape[1]
    d = cand - k0[:, None]

    best_rss = np.full(B, np.inf)
    best_k = np.zeros(B)
    best_eig = np.zeros((B, q))
    min_rel = np.full(B, np.inf)
    for sl in _blocks(B, len(grid) * q * q, _BLOCK_ELEMS * 4):
        dd = d[sl, :, None, None]
        gram = gram0[sl, None] + dd * cross[sl, None] + (dd * dd * m)
        eig = np.linalg.eigvalsh(gram)
        trace = np.trace(gram, axis1=2, axis2=3)
        rss1 = np.maximum(trace - eig[:, :, -1], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(trace > 0, rss1 / trace, 0.0)
        min_rel[sl] = rel.min(axis=1)
        b_rss, b_k, b_eig = best_rss[sl], best_k[sl], best_eig[sl]
        for j in range(len(grid)):
            upd = rss1[:, j] < b_rss * (1 - 1e-9)
            b_rss = np.where(upd, rss1[:, j], b_rss)
            b_k = np.where(upd, cand[sl, j], b_k)
            b_eig[upd] = eig[upd, j]
        best_rss[sl], best_k[sl] = b_rss, b_k
    sv = np.sqrt(np.clip(best_eig[:, ::-1], 0.0, None))
    return best_k, sv, min_rel < _GRAM_MIN_REL


def _optshrink_rows(sv: Float, P: int, nc: int) -> Float:
    """``_optshrink_factor`` for every row of singular values."""
    f = np.ones(sv.shape[0])
    if sv.shape[1] < 2 or min(P, nc) < 2:
        return f
    s1 = sv[:, 0]
    med = np.median(sv, axis=1)
    beta = min(P, nc) / max(P, nc)
    sn = med / np.sqrt(_mp_median(round(beta, 4)))
    thr = (1.0 + np.sqrt(beta)) * sn
    rows = np.flatnonzero((s1 >= _EPS) & (med >= _EPS) & (s1 > thr))
    s1l, snl = s1.tolist(), sn.tolist()
    for b in rows.tolist():
        A = math.pow(s1l[b], 2.0) - (1.0 + beta) * math.pow(snl[b], 2.0)
        disc = math.pow(A, 2.0) - 4.0 * beta * math.pow(snl[b], 4.0)
        if disc <= 0.0:
            continue
        star = math.sqrt(A + math.sqrt(disc)) / math.sqrt(2.0)
        f[b] = min(max(star / s1l[b], _EPS), 1.0)
    return f


# ── Shape ──────────────────────────────────────────────────────────────


def _shape_rows(prop: Float, nc: int) -> Float:
    """Frozen Shape (``_shape_window`` + ``_estimate_shape``).

    ``prop`` holds the proportions as ``(series, cycle, phase)``.
    """
    B, _, P = prop.shape
    max_lag = min(nc - 1, _PHASE_NOISE_K)
    pm = np.ascontiguousarray(prop.transpose(0, 2, 1))  # (series, phase, cycle)
    D = np.empty((B, max_lag))
    buf = np.empty((B, P, nc - 1))
    for h in range(1, max_lag + 1):
        diff = np.subtract(pm[:, :, h:], pm[:, :, :-h], out=buf[:, :, : nc - h])
        D[:, h - 1] = np.einsum("bpc,bpc->b", diff, diff) / (nc - h)
    Ks = np.arange(1, max_lag + 1, dtype=float)
    cs = np.cumsum(D, axis=1)
    zero = np.zeros((B, 1))
    cD = np.concatenate([zero, cs[:, :-1]], axis=1)
    cdD = np.concatenate([zero, np.cumsum(Ks * D, axis=1)[:, :-1]], axis=1)
    Bk = cs / Ks - (Ks * cD - cdD) / Ks**2
    K = np.minimum(np.argmin(Bk, axis=1) + 1, nc)

    S = np.empty((B, P))
    for kv in np.unique(K).tolist():
        rows = np.flatnonzero(kv == K)
        S[rows] = pm[rows][:, :, nc - kv :].mean(axis=2)
    S /= np.maximum(S.sum(axis=1), _EPS)[:, None]
    return S


def _shape2_rows(L: Float, cp: int, nc: int) -> tuple[Float, Mask]:
    """``_compute_shape2`` for every row.  Returns ``(S2, failed)``."""
    B = L.shape[0]
    nc2 = nc // cp
    rem = nc - nc2 * cp
    cls = np.ascontiguousarray(L[:, : nc2 * cp].reshape(B, nc2, cp).transpose(0, 2, 1))
    raw = np.empty((B, cp))
    raw[:, rem:] = cls[:, rem:].mean(axis=2)
    if rem:
        ext = np.concatenate([cls[:, :rem], L[:, nc2 * cp :, None]], axis=2)
        raw[:, :rem] = ext.mean(axis=2)
    raw_mean = raw.mean(axis=1)
    failed = raw_mean < _EPS
    raw = raw / np.where(failed, 1.0, raw_mean)[:, None]

    t = np.arange(cp, dtype=float)
    cos_b = np.cos(2 * np.pi * t / cp)
    sin_b = np.sin(2 * np.pi * t / cp)
    c = raw - 1.0
    a = 2.0 * np.mean(c * cos_b, axis=1)
    b = 2.0 * np.mean(c * sin_b, axis=1)
    harm = 1.0 + a[:, None] * cos_b + b[:, None] * sin_b
    rss_flat = np.sum(c**2, axis=1)
    rss_harm = np.sum((raw - harm) ** 2, axis=1)
    bic_flat = cp * np.log(np.maximum(rss_flat / cp, _EPS_LOG))
    bic_harm = cp * np.log(np.maximum(rss_harm / cp, _EPS_LOG)) + 2 * np.log(cp)
    prior = np.where((bic_harm < bic_flat)[:, None], harm, 1.0)
    w = nc2 / (nc2 + cp)
    S2 = w * raw + (1 - w) * prior
    S2 = np.maximum(S2, _EPS_SHAPE)
    S2 = S2 / S2.mean(axis=1)[:, None]
    return S2, failed


# ── Box-Cox ────────────────────────────────────────────────────────────


def _fminbound_rows(
    f: Callable[[Float, Index | None], Float],
    x1: Float,
    x2: Float,
    xatol: float = 1e-5,
    maxfun: int = 500,
) -> tuple[Float, Float, Index]:
    """SciPy's bounded scalar minimiser (Brent), run on many problems at once.

    Follows ``scipy.optimize`` ``_minimize_scalar_bounded`` step for step,
    so each row visits the points the scalar routine would visit.
    ``f(x, rows)`` evaluates the objective of the given rows (``None``: all).
    Returns ``(x, f(x), flag)``.
    """
    nrow = len(x1)
    sqrt_eps = math.sqrt(2.2e-16)
    gm = 0.5 * (3.0 - math.sqrt(5.0))
    third = xatol / 3.0
    # State rows: a, b, fulc, nfc, xf, rat, e, fx, ffulc, fnfc.
    st = np.empty((10, nrow))
    st[0], st[1] = x1, x2
    st[2] = st[0] + gm * (st[1] - st[0])
    st[3] = st[4] = st[2]
    st[5] = st[6] = 0.0
    st[7] = st[8] = st[9] = f(st[4].copy(), None)
    fu = np.full(nrow, np.inf)
    num = 1
    flag = np.zeros(nrow, dtype=np.intp)
    tol1 = sqrt_eps * np.abs(st[4]) + third
    act = np.abs(st[4] - 0.5 * (st[0] + st[1])) > (2.0 * tol1 - 0.5 * (st[1] - st[0]))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while True:
            n_act = int(np.count_nonzero(act))
            if n_act == 0:
                break
            full = n_act == nrow
            s = None if full else np.flatnonzero(act)
            a_, b_, fulc_, nfc_, xf_, rat_, e_, fx_, ffulc_, fnfc_ = st if full else st[:, s]
            xm_ = 0.5 * (a_ + b_)
            tol1_ = sqrt_eps * np.abs(xf_) + third
            tol2_ = 2.0 * tol1_

            # Parabolic fit, accepted only where the scalar routine accepts it.
            r = (xf_ - nfc_) * (fx_ - ffulc_)
            q = (xf_ - fulc_) * (fx_ - fnfc_)
            p = (xf_ - fulc_) * q - (xf_ - nfc_) * r
            q = 2.0 * (q - r)
            p = np.where(q > 0.0, -p, p)
            q = np.abs(q)
            accept = (
                (np.abs(e_) > tol1_)
                & (np.abs(p) < np.abs(0.5 * q * e_))
                & (p > q * (a_ - xf_))
                & (p < q * (b_ - xf_))
            )
            rat_p = (p + 0.0) / q
            x_p = xf_ + rat_p
            near = ((x_p - a_) < tol2_) | ((b_ - x_p) < tol2_)
            si = np.sign(xm_ - xf_) + ((xm_ - xf_) == 0)
            rat_p = np.where(near, tol1_ * si, rat_p)
            # Golden-section step everywhere else.
            e_g = np.where(xf_ >= xm_, a_ - xf_, b_ - xf_)
            e_n = np.where(accept, rat_, e_g)
            rat_n = np.where(accept, rat_p, gm * e_g)

            si = np.sign(rat_n) + (rat_n == 0)
            x = xf_ + si * np.maximum(np.abs(rat_n), tol1_)
            fu_ = f(x, s)
            num += 1

            le = fu_ <= fx_
            ge = x >= xf_
            new = np.empty((10, n_act))
            new[0] = np.where(le == ge, np.where(le, xf_, x), a_)
            new[1] = np.where(le == ge, b_, np.where(le, xf_, x))
            c1 = ~le & ((fu_ <= fnfc_) | (nfc_ == xf_))
            c2 = ~le & ~c1 & ((fu_ <= ffulc_) | (fulc_ == xf_) | (fulc_ == nfc_))
            move = le | c1
            new[2] = np.where(move, nfc_, np.where(c2, x, fulc_))
            new[8] = np.where(move, fnfc_, np.where(c2, fu_, ffulc_))
            new[3] = np.where(le, xf_, np.where(c1, x, nfc_))
            new[9] = np.where(le, fx_, np.where(c1, fu_, fnfc_))
            new[4] = np.where(le, x, xf_)
            new[7] = np.where(le, fu_, fx_)
            new[5], new[6] = rat_n, e_n
            tol1_n = sqrt_eps * np.abs(new[4]) + third
            half_n = 0.5 * (new[1] - new[0])
            go = np.abs(new[4] - 0.5 * (new[0] + new[1])) > (2.0 * tol1_n - half_n)
            if full:
                st, fu, act = new, fu_, go
            else:
                st[:, s], fu[s], act[s] = new, fu_, go
            if num >= maxfun:
                flag[act] = 1
                break
    flag[np.isnan(st[4]) | np.isnan(st[7]) | np.isnan(fu)] = 2
    return st[4], st[7], flag


def _bc_lambda_rows(Lw: Float) -> Float:
    """``_bc_lambda`` for every row of a strictly positive ``Lw``."""
    B, n = Lw.shape
    lam = np.ones(B)
    if n < _MIN_POSITIVE_FOR_BC:
        return lam
    logy = np.log(Lw)
    good = np.isfinite(logy).all(axis=1) & (np.ptp(logy, axis=1) != 0.0)
    rows = np.flatnonzero(good)
    if len(rows) == 0:
        return lam
    lg = logy if len(rows) == B else logy[rows]
    nb = len(rows)
    lams = _BC_GRID
    mean = lg.mean(axis=1)
    lc = lg - mean[:, None]
    s_log = lg.sum(axis=1)
    var = np.empty((nb, len(lams)))
    var[:, 0] = np.var(lg, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        for sl in _blocks(nb, (len(lams) - 1) * n):
            var[sl, 1:] = np.var(np.exp(lams[None, 1:, None] * lc[sl, None, :]), axis=2)
        var[:, 1:] = var[:, 1:] * np.exp((2 * lams[1:])[None, :] * mean[:, None]) / lams[1:] ** 2
    llf = (lams - 1.0)[None, :] * s_log[:, None] - (0.5 * n) * np.log(np.maximum(var, _EPS_LOG_BC))
    llf = np.where(np.isfinite(llf), llf, -np.inf)
    i = np.argmax(llf, axis=1)
    best = llf[np.arange(nb), i]
    lo = lams[np.maximum(i - 1, 0)]
    hi = lams[np.minimum(i + 1, len(lams) - 1)]
    var0 = var[:, 0]

    def neg_llf(x: Float, sel: Index | None) -> Float:
        # ``-llf`` at one ``x`` per row; ``x > 0`` except where the bracket starts at 0.
        if sel is None:
            lc_, mean_, s_log_, v0 = lc, mean, s_log, var0
        else:
            lc_, mean_, s_log_, v0 = lc[sel], mean[sel], s_log[sel], var0[sel]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            v = np.var(np.exp(x[:, None] * lc_), axis=1) * np.exp(2 * x * mean_)
            v = np.where(x > 0.0, v / _pow_scalar(x, 2.0), v0)
            out = -((x - 1.0) * s_log_ - (0.5 * n) * np.log(v))
        out[~np.isfinite(v) | (v <= 0.0)] = np.inf
        return out  # type: ignore[no-any-return]

    xf, fx, flag = _fminbound_rows(neg_llf, lo, hi)
    use = (flag == 0) & (fx <= -best)
    lam_g = np.clip(np.where(use, xf, lams[i]), 0.0, 1.0)
    lam[rows] = np.where(np.isfinite(best), lam_g, 1.0)
    return lam


def _bc_rows(y: Float, lam: Float) -> Float:
    """``_bc`` with one ``lam`` per row."""
    y = np.maximum(y, _EPS_BOXCOX)
    one = lam == 1.0
    if one.all():
        return (y - 1) / 1.0  # type: ignore[no-any-return]
    out = np.empty_like(y)
    zero = lam == 0.0
    half = lam == 0.5
    rest = ~(one | zero | half)
    if one.any():
        out[one] = (y[one] - 1) / 1.0
    if zero.any():
        out[zero] = np.log(y[zero])
    if half.any():
        out[half] = (np.sqrt(y[half]) - 1) / 0.5
    if rest.any():
        lr = lam[rest][:, None]
        out[rest] = (np.power(y[rest], lr) - 1) / lr
    return out


def _bc_inv_rows(z: Float, lam: Float) -> Float:
    """``_bc_inv`` on ``(series, sample, step)`` with one ``lam`` per series."""
    one = lam == 1.0
    if one.all():
        return np.minimum(np.maximum(z * 1.0 + 1, _EPS), np.exp(float(_BC_EXP_CLIP)))  # type: ignore[no-any-return]
    out = np.empty_like(z)
    zero = lam == 0.0
    if zero.any():
        out[zero] = np.exp(np.clip(z[zero], -_BC_EXP_CLIP, _BC_EXP_CLIP))
    nz = np.flatnonzero(~zero)
    if len(nz):
        ln = lam[nz]
        base = np.maximum(z[nz] * ln[:, None, None] + 1, _EPS)
        base = np.minimum(base, np.exp(_BC_EXP_CLIP * ln)[:, None, None])
        one = ln == 1.0
        half = ln == 0.5
        rest = ~(one | half)
        if rest.all():
            out[nz] = np.power(base, (1 / ln)[:, None, None])
        else:
            res = np.empty_like(base)
            if one.any():
                res[one] = base[one]
            if half.any():
                res[half] = np.square(base[half])
            if rest.any():
                res[rest] = np.power(base[rest], (1 / ln[rest])[:, None, None])
            out[nz] = res
    return out


# ── Level Ridge ────────────────────────────────────────────────────────


def _ridge_rows(X: Float, y: Float) -> tuple[Float, Float, Float, Float, Float, Float]:
    """``_ridge_sa`` on stacks.  Returns ``(beta, loo, Vt, s, d_avg, gap)``.

    ``gap`` is the smallest ``1 - leverage`` of a series, over the penalties
    that carry weight and the soft average.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s2 = s**2
    Uty = _mv(U.transpose(0, 2, 1), y)
    U2 = U**2
    D = s2[:, None, :] / (s2[:, None, :] + _ALPHAS[:, None])  # (series, alpha, rank)

    # Leave-one-out error of every penalty, as (series, alpha, observation).
    Ut = U.transpose(0, 2, 1)
    H = np.matmul(D, U2.transpose(0, 2, 1))
    R = np.matmul(D * Uty[:, None, :], Ut)
    np.subtract(y[:, None, :], R, out=R)
    np.subtract(1, H, out=H)
    gap_alpha = H.min(axis=2)
    np.maximum(H, _EPS, out=H)
    np.divide(R, H, out=R)
    gcv = np.einsum("ban,ban->ba", R, R) / R.shape[2]

    gcv_min = np.min(gcv, axis=1)
    log_w = -(gcv - gcv_min[:, None]) / np.maximum(gcv_min, _EPS)[:, None]
    log_w -= np.max(log_w, axis=1)[:, None]
    w = np.exp(log_w)
    w /= w.sum(axis=1)[:, None]
    w = np.where(w >= _EPS_WEIGHT, w, 0.0)

    d_avg = _mv(D.transpose(0, 2, 1), w)
    beta = _mv(Vt.transpose(0, 2, 1), d_avg * Uty / np.maximum(s, _EPS))
    residuals = y - _mv(X, beta)
    h_avg = _mv(U2, d_avg)
    loo_raw = residuals / np.maximum(1 - h_avg, _EPS)
    loo = loo_raw / np.sqrt(np.maximum(1 + h_avg, _EPS))
    gap = np.min(np.where(w > 0.0, gap_alpha, np.inf), axis=1)
    return beta, loo, Vt, s, d_avg, np.minimum(gap, np.min(1 - h_avg, axis=1))


def _phi_rows(L_bc: Float) -> Float:
    """``_estimate_phi`` for every row."""
    dL = np.diff(L_bc, axis=1)
    if dL.shape[1] < 5:
        return np.zeros(dL.shape[0])
    dc = np.ascontiguousarray(dL - dL.mean(axis=1)[:, None])
    c0 = _dot(dc, dc)
    c1 = _dot(np.ascontiguousarray(dc[:, :-1]), np.ascontiguousarray(dc[:, 1:]))
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.maximum(c1 / c0, 0.0)
    return np.where(c0 < _EPS, 0.0, phi)  # type: ignore[no-any-return]


# ── Fit: everything of ``forecast`` that does not draw random numbers ──


class _Fit:
    """Fitted quantities of a group of series (same period, same number of cycles)."""

    P: int
    nc: int
    m: int
    max_cp: int
    nb: int
    n_train: int
    nf: int
    redo: Mask  # series that must go through ``forecast`` itself
    k: Float  # location shift
    S: Float  # frozen Shape, (series, phase)
    S2f: Float | None  # Shape₂ of the forecast cycles
    lam: Float  # Box-Cox lambda
    last_L: Float
    beta: Float
    damped: Float
    h_test: Float
    L_hist: Float
    pool: Float | None  # unit leave-one-out residuals to bootstrap from
    sigma2: Float
    R: Float | None  # phase-noise residuals, (series, cycle, phase)


def _fit_rows(
    P: int,
    secondary: tuple[int, ...],
    nc: int,
    period: int,
    tail: Float,
    scale: Float,
    y_min: Float,
    horizon: int,
) -> _Fit:
    """Steps 3b–14 of ``forecast`` for series with period ``P`` and ``nc`` cycles."""
    B = tail.shape[0]
    fit = _Fit()
    fit.P, fit.nc = P, nc
    redo = np.zeros(B, dtype=bool)

    # Location shift, folded matrix (series, cycle, phase), Level.
    if P == 1:
        k = np.maximum(_SHIFT_P1 * scale - y_min, 0.0)
        L_raw = tail + k[:, None]
        L = L_raw
        M = None
    else:
        k, sv, low = _shift_rows(tail, scale, y_min, P, nc)
        redo |= low
        M = (tail + k[:, None]).reshape(B, nc, P)
        L_raw = M.sum(axis=2)
        L = L_raw * _optshrink_rows(sv, P, nc)[:, None]
    redo |= ~(L_raw > _EPS).all(axis=1)

    # Frozen Shape.  With P = 1 every proportion is 1, so is the Shape.
    S: Float
    if M is None:
        S = np.ones((B, 1))
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            S = _shape_rows(M / L_raw[:, :, None], nc)
    m = int(np.ceil(horizon / P))

    # Secondary period: Shape₂ on the Level.
    cross_periods, max_cp = _compute_cross_periods(list(secondary), P, period, nc)
    cp_main = cross_periods[0] if cross_periods else 0
    S2f = None
    L_work = L
    if cp_main >= 2 and nc // cp_main >= 2:
        S2, failed = _shape2_rows(L, cp_main, nc)
        redo |= failed
        L_work = L / np.maximum(S2[:, np.arange(nc) % cp_main], _EPS)
        S2f = S2[:, (nc + np.arange(m)) % cp_main]
    redo |= ~(L_work > 0).all(axis=1)
    if redo.any():
        L_work = np.where(redo[:, None], 1.0, L_work)

    # Box-Cox and innovation centring.
    lam = _bc_lambda_rows(L_work)
    L_bc = _bc_rows(L_work, lam)
    last_L = L_bc[:, -1]
    L_innov = L_bc - last_L[:, None]

    # Level Ridge.
    start = max(1, max_cp) if max_cp >= 2 else 1
    if nc - start < _MIN_COMPLETE and max_cp >= 2:
        max_cp = 0
        start = 1
    n_train = nc - start
    nb = 2
    nf = nb + 1 + (1 if max_cp >= 2 else 0)
    X = np.empty((B, n_train, nf))
    X[:, :, 0] = 1.0
    X[:, :, 1] = (np.arange(nc, dtype=float) / nc)[start:]
    is_diff = _DIFF_TARGET and n_train >= 3
    if is_diff:
        y_t = np.diff(L_innov[:, start - 1 :], axis=1)
        X[:, :, nb] = -L_innov[:, start - 1 : -1]
    else:
        y_t = np.ascontiguousarray(L_innov[:, start:])
        X[:, :, nb] = L_innov[:, start - 1 : -1]
    if max_cp >= 2:
        X[:, :, nb + 1] = L_innov[:, start - max_cp : nc - max_cp]
    beta = np.empty((B, nf))
    loo = np.empty((B, n_train))
    r = min(n_train, nf)
    Vt = np.empty((B, r, nf))
    s = np.empty((B, r))
    d_avg = np.empty((B, r))
    gap = np.empty(B)
    for sl in _blocks(B, n_train * _N_ALPHAS):
        beta[sl], loo[sl], Vt[sl], s[sl], d_avg[sl], gap[sl] = _ridge_rows(X[sl], y_t[sl])
    with np.errstate(invalid="ignore"):
        redo |= ~(gap >= _LOO_MIN_GAP)
    if is_diff:
        beta[:, nb] = 1.0 - beta[:, nb]

    # Damped trend.
    phi = np.minimum(_phi_rows(L_bc), 1.0 - _EPS)
    j = np.arange(1, m + 1, dtype=float)
    with np.errstate(invalid="ignore"):
        ph = phi[:, None]
        damped = ((nc - 1) + ph * (1.0 - np.power(ph, j[None, :])) / (1.0 - ph)) / nc
    damped = np.where((phi <= _EPS)[:, None], (nc - 1.0) / nc, damped)

    # Test-point leverages along the point path.
    hist = max(1, max_cp)
    Lp = np.concatenate([L_innov[:, nc - hist :], np.zeros((B, m))], axis=1)
    h_test = np.empty((B, m))
    proj = Vt / np.maximum(s, _EPS)[:, :, None]
    x_j = np.zeros((B, nf))
    x_j[:, 0] = 1.0
    for jj in range(m):
        ti = hist + jj
        pred = beta[:, 0] + beta[:, 1] * damped[:, jj] + beta[:, nb] * Lp[:, ti - 1]
        if max_cp >= 2:
            pred = pred + beta[:, nb + 1] * Lp[:, ti - max_cp]
        Lp[:, ti] = pred
        x_j[:, 1] = damped[:, jj]
        x_j[:, nb] = -Lp[:, ti - 1] if is_diff else Lp[:, ti - 1]
        if max_cp >= 2:
            x_j[:, nb + 1] = Lp[:, ti - max_cp]
        u = _mv(proj, x_j)
        h_test[:, jj] = np.sum(u**2 * d_avg, axis=1)
    h_test = np.clip(h_test, 0.0, 10.0)

    # Level noise pool (bootstrap of the unit leave-one-out residuals).
    if _LEVEL_NOISE_MODE == "bootstrap" and n_train >= 4:
        loo_std = np.maximum(np.std(loo, axis=1), _EPS)
        fit.pool = (loo - np.mean(loo, axis=1)[:, None]) / loo_std[:, None]
        fit.sigma2 = np.var(loo, axis=1)
    else:
        fit.pool = None
        fit.sigma2 = np.mean(loo**2, axis=1)

    # Phase noise: centred relative residuals of the last cycles.
    if M is None:
        fit.R = None
    else:
        K_r = min(_PHASE_NOISE_K, nc)
        fitted = S[:, None, :] * L_raw[:, nc - K_r :, None]
        fr = np.abs(fitted)
        flat = fr.reshape(B, -1)
        clamp = np.maximum(np.median(flat, axis=1) * 0.1, _EPS_BOXCOX)
        for b in np.flatnonzero(~(flat > _EPS).all(axis=1)).tolist():
            vals = flat[b][flat[b] > _EPS]
            clamp[b] = max(float(np.median(vals)) * 0.1, _EPS_BOXCOX) if len(vals) else _EPS_BOXCOX
        R = (M[:, nc - K_r :, :] - fitted) / np.maximum(fr, clamp[:, None, None])
        if K_r >= 2:
            R = R - R.mean(axis=1, keepdims=True)
        fit.R = R

    fit.m, fit.max_cp, fit.nb, fit.n_train, fit.nf = m, max_cp, nb, n_train, nf
    fit.redo, fit.k, fit.S, fit.S2f, fit.lam, fit.last_L = redo, k, S, S2f, lam, last_L
    fit.beta, fit.damped, fit.h_test, fit.L_hist = beta, damped, h_test, L_innov[:, nc - hist :]
    return fit


# ── Sample: steps 15–18 of ``forecast`` ────────────────────────────────


def _sample_rows(
    fit: _Fit,
    sl: slice,
    y_floor: Float,
    clip_hi: Float,
    is_int: Mask,
    seeds: list[int | None],
    horizon: int,
    n_samples: int,
    rs: np.random.RandomState,
) -> Float:
    """Sample paths of the rows ``sl`` of a fit, shape ``(rows, n_samples, horizon)``."""
    P, nc, m, max_cp, nb = fit.P, fit.nc, fit.m, fit.max_cp, fit.nb
    beta, damped, h_test, L_hist = fit.beta[sl], fit.damped[sl], fit.h_test[sl], fit.L_hist[sl]
    B = beta.shape[0]
    nu = max(fit.n_train - fit.nf, 3)
    K_r = min(_PHASE_NOISE_K, nc)

    # Random draws, one stream per series, in the order ``forecast`` draws.
    noise = np.empty((B, n_samples, m))
    col = np.empty((B, n_samples), dtype=np.intp)
    size = n_samples * m
    pool = None if fit.pool is None else fit.pool[sl]
    for b in range(B):
        rs.seed(seeds[b])
        if pool is not None:
            noise[b] = rs.choice(pool[b], size=size, replace=True).reshape(n_samples, m)
        else:
            noise[b] = rs.standard_t(df=nu, size=(n_samples, m))
        if P > 1:
            col[b] = rs.randint(0, K_r, size=n_samples)
    noise *= np.sqrt(fit.sigma2[sl, None] * (1.0 + h_test))[:, None, :]

    # Level paths.
    Lf = np.empty((B, n_samples, m))
    b_nb = beta[:, nb, None]
    hist = L_hist.shape[1]
    for jj in range(m):
        c0 = (beta[:, 0] + beta[:, 1] * damped[:, jj])[:, None]
        pred = c0 + b_nb * (Lf[:, :, jj - 1] if jj >= 1 else L_hist[:, -1:])
        if max_cp >= 2:
            lag = Lf[:, :, jj - max_cp] if jj >= max_cp else L_hist[:, hist + jj - max_cp, None]
            pred = pred + beta[:, nb + 1, None] * lag
        Lf[:, :, jj] = pred + noise[:, :, jj]

    L_hat = _bc_inv_rows(Lf + fit.last_L[sl, None, None], fit.lam[sl])
    if fit.S2f is not None:
        L_hat = L_hat * fit.S2f[sl, None, :]

    # Level × Shape × (1 + phase noise), minus the location shift.
    k = fit.k[sl]
    if P == 1:
        # Shape and (1 + phase noise) are exactly 1.
        samples = L_hat[:, :, :horizon] - k[:, None, None]
    else:
        step_idx = np.arange(horizon) // P
        phase_idx = np.arange(horizon) % P
        assert fit.R is not None
        R = fit.R[sl]
        pn = R[np.arange(B)[:, None, None], col[:, :, None], phase_idx[None, None, :]]
        pn = pn * (1.0 / np.sqrt(1.0 + h_test[:, step_idx]))[:, None, :]
        shape = fit.S[sl][:, phase_idx][:, None, :]
        samples = L_hat[:, :, step_idx] * shape * (1 + pn) - k[:, None, None]

    # Clip to the plausible support, snap counts to integers.
    samples = np.clip(samples, y_floor[:, None, None], clip_hi[:, None, None])
    if is_int.all():
        samples = np.round(samples)
    elif is_int.any():
        samples[is_int] = np.round(samples[is_int])
    if _LEVEL_NOISE_MODE == "t" and nu < 50:
        shrink_t = np.sqrt(max(nu - 2.0, 0.5) / nu)
        med = np.median(samples, axis=1, keepdims=True)
        samples = med + shrink_t * (samples - med)
    if not np.isfinite(samples).all():
        for b in np.flatnonzero(~np.isfinite(samples).all(axis=(1, 2))).tolist():
            samples[b] = np.nan_to_num(samples[b], nan=0.0, posinf=float(clip_hi[b]), neginf=0.0)
    return samples


# ── Public entry point ─────────────────────────────────────────────────


def forecast_many(
    ys: Sequence[ArrayLike],
    horizon: int,
    freq: str,
    n_samples: int = 200,
    seeds: Sequence[int | None] | int | None = None,
) -> list[NDArray[np.floating]]:
    """Forecast many series at once.

    Parameters
    ----------
    ys : sequence of array-like
        The series; lengths may differ.
    horizon, freq, n_samples
        As in :func:`forecast`, shared by all series.
    seeds : sequence of int, int or None
        One seed per series, or one value used for every series.

    Returns
    -------
    list of ndarray, each of shape (n_samples, horizon)
        ``out[i]`` is the forecast ``forecast(ys[i], horizon, freq, n_samples,
        seeds[i])`` returns, up to floating-point rounding.
    """
    arrs = [_validate_inputs(y, horizon, freq, n_samples) for y in ys]
    N = len(arrs)
    if seeds is None or isinstance(seeds, (int, np.integer)):
        seed_list: list[int | None] = [seeds] * N  # type: ignore[list-item]
    else:
        seed_list = list(seeds)
        if len(seed_list) != N:
            raise ValueError(f"seeds has {len(seed_list)} entries for {N} series")
    out: list[NDArray[np.floating] | None] = [None] * N
    single: list[int] = []

    period = _get_period(freq)
    cal = _get_periods(freq)
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, a in enumerate(arrs):
        by_len[len(a)].append(i)

    # Stage 1: period selection and whole-series statistics, by length.
    groups: dict[tuple[int, tuple[int, ...], int], list[tuple[NDArray, ...]]] = defaultdict(list)
    for n, members in by_len.items():
        if n < _MIN_COMPLETE:
            single.extend(members)
            continue
        lookback = min(max(horizon * 2, _PHASE_NOISE_K), n)
        for bl in _blocks(len(members), n, _BLOCK_ELEMS * 4):
            sub = np.array(members[bl], dtype=np.intp)
            Y = np.stack([arrs[i] for i in sub.tolist()])
            nan = np.isnan(Y)
            has_nan = bool(nan.any())
            finite = (np.isfinite(Y) | nan) if has_nan else np.isfinite(Y)
            usable = finite.all(axis=1)
            if has_nan:
                # Support bounds come from the observed values only.
                rec = Y[:, n - lookback :]
                with np.errstate(invalid="ignore"):
                    y_hi = np.fmax.reduce(rec, axis=1)  # type: ignore[call-overload]
                    y_lo = np.fmin.reduce(rec, axis=1)  # type: ignore[call-overload]
                    y_min_obs = np.fmin.reduce(Y, axis=1)  # type: ignore[call-overload]
                is_int = np.all((np.round(Y) == Y) | nan, axis=1)
                usable &= ~np.isnan(y_hi)
                Y = Y.copy()
                for r in np.flatnonzero(nan.any(axis=1) & usable).tolist():
                    Y[r] = _interp_nan_1d(Y[r])
            if not usable.all():
                single.extend(sub[~usable].tolist())
                sub, Y = sub[usable], Y[usable]
                if len(sub) == 0:
                    continue
                if has_nan:
                    y_hi, y_lo = y_hi[usable], y_lo[usable]
                    y_min_obs, is_int = y_min_obs[usable], is_int[usable]
            P_sel, had_cand = _select_period_rows(Y, n, period, cal)
            scale = np.std(Y, axis=1)
            flat = ~np.isfinite(scale) | (scale < _EPS)
            if flat.any():
                scale = np.where(flat, np.maximum(np.abs(np.mean(Y, axis=1)), 1.0), scale)
            y_min = np.min(Y, axis=1)
            if not has_nan:
                rec = Y[:, n - lookback :]
                y_hi = np.max(rec, axis=1)
                y_lo = np.min(rec, axis=1)
                y_min_obs = y_min
                is_int = np.all(np.round(Y) == Y, axis=1)
            y_range = np.maximum(y_hi - y_lo, _EPS_SHAPE)
            y_floor = np.where(y_min_obs >= 0.0, 0.0, np.minimum(y_lo - y_range, y_min_obs))
            clip_hi = y_hi + y_range
            for P in np.unique(P_sel).tolist():
                rows = np.flatnonzero(P_sel == P)
                secondary = tuple(p for p in cal if p != P and p > P) if had_cand else ()
                n_complete = n // P
                if P > 1:
                    # Ridge degrees-of-freedom guard of ``forecast`` (step 3a).
                    _, max_cp_est = _compute_cross_periods(list(secondary), P, period, n_complete)
                    start_est = max(1, max_cp_est) if max_cp_est >= 2 else 1
                    nf_est = 3 + (1 if max_cp_est >= 2 else 0)
                    if n_complete - start_est < 2 * nf_est:
                        P, secondary, n_complete = 1, (), n
                nc = min(n_complete, _MAX_COMPLETE)
                cols = (sub, Y[:, n - nc * P :], scale, y_min, y_floor, clip_hi, is_int)
                groups[(P, secondary, nc)].append(tuple(c[rows] for c in cols))

    # Stage 2: fit and sample, by (period, secondary periods, cycles).
    rs = np.random.RandomState(0)
    for (P, secondary, nc), parts in groups.items():
        if len(parts) > 1:
            parts = [tuple(np.concatenate(c) for c in zip(*parts))]
        idx, tail, scale, y_min, y_floor, clip_hi, is_int = parts[0]
        m = int(np.ceil(horizon / P))
        for fl in _blocks(len(idx), nc * P, _BLOCK_ELEMS * 2):
            fit = _fit_rows(P, secondary, nc, period, tail[fl], scale[fl], y_min[fl], horizon)
            ids = idx[fl]
            fy_floor, fclip_hi, fis_int = y_floor[fl], clip_hi[fl], is_int[fl]
            for sl in _blocks(len(ids), n_samples * max(horizon, m)):
                sids = ids[sl].tolist()
                sseeds = [seed_list[i] for i in sids]
                lo, hi, snap = fy_floor[sl], fclip_hi[sl], fis_int[sl]
                samples = _sample_rows(fit, sl, lo, hi, snap, sseeds, horizon, n_samples, rs)
                redo = fit.redo[sl]
                for b, i in enumerate(sids):
                    if redo[b]:
                        single.append(i)
                    else:
                        out[i] = samples[b]

    for i in single:
        out[i] = forecast(arrs[i], horizon, freq, n_samples=n_samples, seed=seed_list[i])
    return out  # type: ignore[return-value]
