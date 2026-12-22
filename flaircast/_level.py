"""Level forecasting primitives.

This module hosts the per-period Level pipeline:

- Box-Cox transform (`_bc_lambda`, `_bc`, `_bc_inv`)
- Ridge regression with LOOCV soft-average and LWCP normalization
  (`_ridge_sa`)
- Gavish-Donoho 2014 optimal Frobenius shrinkage of the rank-1 singular
  value of the period-folded snapshot (`_optshrink_factor`)
- Damped-trend coefficient estimator (`_estimate_phi`)

The Level itself (per-period sums of the period-folded matrix) is built
inside `_forecast`; this module provides the operators that act on it.
Every operator takes a stack: one series per row.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from ._constants import (
    _ALPHA_LOG_MAX,
    _ALPHA_LOG_MIN,
    _BC_EXP_CLIP,
    _EPS,
    _EPS_BOXCOX,
    _EPS_WEIGHT,
    _MIN_POSITIVE_FOR_BC,
    _N_ALPHAS,
)
from ._stack import Float, Index, _blocks, _dot, _fminbound, _mv, _pow_scalar

# Grid over the admissible Box-Cox range [0, 1] for `_bc_lambda`.
_BC_GRID = np.linspace(0.0, 1.0, 41)
_EPS_LOG_BC = 1e-300
# Ridge penalties of the LOOCV soft-average.
_ALPHAS = np.logspace(_ALPHA_LOG_MIN, _ALPHA_LOG_MAX, _N_ALPHAS)

# ── Box-Cox ─────────────────────────────────────────────────────────────


def _bc_lambda(L: Float) -> Float:
    """Maximum-likelihood Box-Cox lambda on ``[0, 1]``, falling back to 1.0.

    The clip keeps the recovered Level on a stable scale: `lam = 0` is
    log, `lam = 1` is identity, intermediate values smoothly interpolate.

    Because only ``[0, 1]`` is ever used, the profile log-likelihood
    ``(λ − 1) Σ log y − (n / 2) log Var(bc(y, λ))`` is evaluated on a
    grid over that interval in one vectorised pass, then refined by a
    bounded scalar search between the best grid point's neighbours.  This gives
    the same answer as ``scipy.stats.boxcox`` followed by the clip, up
    to ~1e-4 in ``λ``, at a small fraction of the cost.

    ``L`` is ``(series, cycle)``.  Only the positive values of a series
    enter its likelihood.
    """
    B, n = L.shape
    lam = np.ones(B)
    with np.errstate(invalid="ignore"):
        positive = L > 0
    whole = positive.all(axis=1)
    if not whole.all():
        # A different number of values per series: one series at a time.
        for b in np.flatnonzero(~whole).tolist():
            lam[b] = _bc_lambda(L[b, positive[b]][None])[0] if positive[b].any() else 1.0
        rows = np.flatnonzero(whole)
        if len(rows):
            lam[rows] = _bc_lambda(L[rows])
        return lam
    if n < _MIN_POSITIVE_FOR_BC:
        return lam
    logy = np.log(L)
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
    # bc(y, λ) for λ > 0 is (y^λ − 1)/λ; its variance equals Var(y^λ)/λ².
    # λ = 0 is the log transform.  Centering log y before exponentiating
    # rescales y^λ by a constant factor exp(λ·mean log y); undo it in the
    # variance.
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

    xf, fx, flag = _fminbound(neg_llf, lo, hi)
    use = (flag == 0) & (fx <= -best)
    lam_g = np.clip(np.where(use, xf, lams[i]), 0.0, 1.0)
    lam[rows] = np.where(np.isfinite(best), lam_g, 1.0)
    return lam


def _bc(y: Float, lam: Float) -> Float:
    """Forward Box-Cox of ``(series, cycle)`` with one ``lam`` per series.

    `lam = 0` is short-circuited to `log`.
    """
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


def _bc_inv(z: Float, lam: Float) -> Float:
    """Inverse Box-Cox of ``(series, sample, step)`` with one ``lam`` per series.

    Guards against overflow for both ``lam = 0`` and ``lam > 0``.
    """
    one = lam == 1.0
    if one.all():
        return np.minimum(np.maximum(z * 1.0 + 1, _EPS), np.exp(float(_BC_EXP_CLIP)))  # type: ignore[no-any-return]
    out = np.empty_like(z)
    zero = lam == 0.0
    if zero.any():
        out[zero] = np.exp(np.clip(z[zero], -_BC_EXP_CLIP, _BC_EXP_CLIP))
    nz = np.flatnonzero(~zero)
    if len(nz):
        # For lam > 0, (z*lam + 1)^(1/lam) can overflow when z is large
        # and lam is small.  Clip the base to prevent inf: exp(30 * lam)
        # stays in float64.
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


# ── Ridge with Soft-Average GCV ────────────────────────────────────────


def _ridge_sa(X: Float, y: Float) -> tuple[Float, Float, Float, Float, Float]:
    """Ridge regression with LOOCV soft-average over 25 log-spaced alphas.

    Under the LSR1 model, this is local linear regression at the boundary
    `u = 1` with bandwidth `h = ∞` (global fit).  The regularization
    `alpha` is selected by LOOCV soft-averaging — a single SVD covers all
    alphas, so the cost is constant in the grid size.

    ``X`` is ``(series, n, p)`` and ``y`` is ``(series, n)``.

    Returns
    -------
    beta : ndarray, shape (series, p)
        Soft-averaged coefficient vector.
    loo : ndarray, shape (series, n)
        LWCP-normalized LOO residuals: `e_i^LOO / sqrt(1 + h_ii)`.
        Under LWCP (Fadnavis et al., 2026), this normalization removes
        leverage-dependent heteroscedasticity, producing approximately
        exchangeable scores.  The test-point interval is then scaled by
        `sqrt(1 + h_test)` per horizon to restore the correct variance.
    Vt, s : ndarray
        Right singular vectors and singular values from the single SVD.
    d_avg : ndarray, shape (series, rank)
        Soft-averaged spectral filter `s² / (s² + α)`; its sum is the
        effective Ridge degrees of freedom `tr(H)`.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s2 = s**2
    Uty = _mv(U.transpose(0, 2, 1), y)
    U2 = U**2
    D = s2[:, None, :] / (s2[:, None, :] + _ALPHAS[:, None])  # (series, alpha, rank)

    # LOOCV for each alpha, as (series, alpha, observation).
    H = np.matmul(D, U2.transpose(0, 2, 1))
    R = np.matmul(D * Uty[:, None, :], U.transpose(0, 2, 1))
    np.subtract(y[:, None, :], R, out=R)
    np.subtract(1, H, out=H)
    np.maximum(H, _EPS, out=H)
    np.divide(R, H, out=R)
    gcv = np.einsum("ban,ban->ba", R, R) / R.shape[2]

    # Softmax weights (temperature = gcv_min)
    gcv_min = np.min(gcv, axis=1)
    log_w = -(gcv - gcv_min[:, None]) / np.maximum(gcv_min, _EPS)[:, None]
    log_w -= np.max(log_w, axis=1)[:, None]
    w = np.exp(log_w)
    w /= w.sum(axis=1)[:, None]
    w = np.where(w >= _EPS_WEIGHT, w, 0.0)

    # Weighted-average beta and hat-matrix diagonal
    d_avg = _mv(D.transpose(0, 2, 1), w)
    beta = _mv(Vt.transpose(0, 2, 1), d_avg * Uty / np.maximum(s, _EPS))

    # LWCP-normalized LOO residuals (see docstring above).
    residuals = y - _mv(X, beta)
    h_avg = _mv(U2, d_avg)
    loo_raw = residuals / np.maximum(1 - h_avg, _EPS)
    loo = loo_raw / np.sqrt(np.maximum(1 + h_avg, _EPS))
    return beta, loo, Vt, s, d_avg


# ── Gavish-Donoho 2014 optimal Frobenius shrinkage ─────────────────────


def _optshrink_factor(sv: Float, P: int, n_complete: int) -> Float:
    """Gavish-Donoho 2014 optimal Frobenius shrinkage factor from
    pre-computed singular values.

    Returns ``c ∈ (0, 1]`` per series such that ``L * c`` is the
    minimax-optimal rank-1 Level under the spiked rectangular model.  The
    singular values ``sv`` (``(series, rank)``, largest first) are those
    ``_rank1_shift`` already has for the chosen shift — no additional
    matrix decomposition.

    Falls back to ``1.0`` when the spectrum is degenerate or the top
    singular value is subcritical.
    """
    f = np.ones(sv.shape[0])
    if sv.shape[1] < 2 or min(P, n_complete) < 2:
        return f
    s1 = sv[:, 0]
    med = np.median(sv, axis=1)
    beta = min(P, n_complete) / max(P, n_complete)
    sn = med / np.sqrt(_mp_median(round(beta, 4)))
    thr = (1.0 + np.sqrt(beta)) * sn
    rows = np.flatnonzero((s1 >= _EPS) & (med >= _EPS) & (s1 > thr))
    # Squares of values above about 1e77 overflow; ``f`` then stays at 1.
    with np.errstate(over="ignore", invalid="ignore"):
        for b in rows.tolist():
            # Gavish-Donoho 2014 Corollary 1 / SIAM 2017 eq. 3.2:
            #   σ* = (1/√2) · √(A + √(A² − 4βσ⁴))
            A = s1[b] ** 2 - (1.0 + beta) * sn[b] ** 2
            disc = A**2 - 4.0 * beta * sn[b] ** 4
            if not disc > 0.0:
                continue
            star = np.sqrt(A + np.sqrt(disc)) / np.sqrt(2.0)
            f[b] = min(max(star / s1[b], _EPS), 1.0)
    return f


@lru_cache(maxsize=128)
def _mp_median(beta: float) -> float:
    """Median of the Marchenko–Pastur distribution at aspect ratio ``β``.

    The MP density on ``[y_-, y_+]`` with ``y_± = (1 ± √β)²`` is

        ρ(y) = √((y_+ − y)(y − y_-)) / (2π β y),

    and the median ``μ_β`` is the unique value in ``(y_-, y_+)`` whose
    cumulative density equals ``0.5``.  No closed form exists; we solve
    the implicit equation numerically and cache the result per ``β``.

    Used by Gavish–Donoho's median-based noise estimator
    ``σ̂ = σ_med / √μ_β`` (see :func:`_optshrink_factor`).
    """
    if beta <= _EPS:
        return 1.0
    b = min(beta, 1.0)
    y_minus = (1.0 - np.sqrt(b)) ** 2
    y_plus = (1.0 + np.sqrt(b)) ** 2

    def density(y: float) -> float:
        if y <= y_minus or y >= y_plus:
            return 0.0
        return float(np.sqrt((y_plus - y) * (y - y_minus)) / (2.0 * np.pi * b * y))

    def cdf_minus_half(m: float) -> float:
        c, _ = quad(density, y_minus, m, limit=100)
        return float(c) - 0.5

    result: float = float(brentq(cdf_minus_half, y_minus + _EPS, y_plus - _EPS, xtol=1e-8))
    return result


# ── Damped trend (LSR1 boundary extrapolation) ─────────────────────────


def _estimate_phi(L_bc: Float) -> Float:
    """Estimate the trend damping factor from `lag-1 autocorr(diff(L_bc))`.

    Under the LSR1 model, `L ∈ Hölder(2)` so the trend change rate is
    bounded.  `phi = max(rho_1(ΔL), 0)` measures trend persistence:
    `phi > 0` means the trend is self-reinforcing; `phi = 0` means
    mean-reverting or noisy, warranting full damping of the linear
    extrapolation.

    ``L_bc`` is ``(series, cycle)``.
    """
    dL = np.diff(L_bc, axis=1)
    if dL.shape[1] < 5:
        return np.zeros(dL.shape[0])
    dc = np.ascontiguousarray(dL - dL.mean(axis=1)[:, None])
    c0 = _dot(dc, dc)
    c1 = _dot(np.ascontiguousarray(dc[:, :-1]), np.ascontiguousarray(dc[:, 1:]))
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.maximum(c1 / c0, 0.0)
    return np.where(c0 < _EPS, 0.0, phi)  # type: ignore[no-any-return]
