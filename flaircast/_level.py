"""Level forecasting primitives.

This module hosts the per-period Level pipeline:

- Box-Cox transform (`_bc_lambda`, `_bc`, `_bc_inv`)
- Ridge regression with LOOCV soft-average and LWCP normalization
  (`_ridge_sa`)
- Gavish-Donoho 2014 optimal Frobenius shrinkage of the rank-1 singular
  value of the period-folded snapshot (`_optshrink_rank1`)
- Damped-trend coefficient estimator (`_estimate_phi`)

The Level itself (per-period sums of the period-folded matrix) is built
inside `_forecast`; this module provides the operators that act on it.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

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

# Grid over the admissible Box-Cox range [0, 1] for `_bc_lambda`.
_BC_GRID = np.linspace(0.0, 1.0, 41)
_EPS_LOG_BC = 1e-300

# ── Box-Cox ─────────────────────────────────────────────────────────────


def _bc_lambda(y: NDArray[np.floating]) -> float:
    """Maximum-likelihood Box-Cox lambda on ``[0, 1]``, falling back to 1.0.

    The clip keeps the recovered Level on a stable scale: `lam = 0` is
    log, `lam = 1` is identity, intermediate values smoothly interpolate.

    Because only ``[0, 1]`` is ever used, the profile log-likelihood
    ``(λ − 1) Σ log y − (n / 2) log Var(bc(y, λ))`` is evaluated on a
    grid over that interval in one vectorised pass, then refined by a
    bounded scalar search between the best grid point's neighbours.  This gives
    the same answer as ``scipy.stats.boxcox`` followed by the clip, up
    to ~1e-4 in ``λ``, at a small fraction of the cost (the scipy MLE
    was ~87 % of total forecast time).
    """
    yp = y[y > 0]
    if len(yp) < _MIN_POSITIVE_FOR_BC:
        return 1.0
    logy = np.log(yp)
    if not np.all(np.isfinite(logy)) or float(np.ptp(logy)) == 0.0:
        return 1.0
    lams = _BC_GRID
    # bc(y, λ) for λ > 0 is (y^λ − 1)/λ; its variance equals Var(y^λ)/λ².
    # λ = 0 is the log transform.
    with np.errstate(over="ignore", invalid="ignore"):
        powed = np.exp(lams[1:, None] * (logy - logy.mean())[None, :])
        var = np.empty(len(lams))
        var[0] = float(np.var(logy))
        # Centering log y before exponentiating rescales y^λ by a constant
        # factor exp(λ·mean log y); undo it in the variance.
        var[1:] = np.var(powed, axis=1) * np.exp(2 * lams[1:] * logy.mean()) / lams[1:] ** 2
    llf = (lams - 1.0) * logy.sum() - 0.5 * len(yp) * np.log(np.maximum(var, _EPS_LOG_BC))
    llf = np.where(np.isfinite(llf), llf, -np.inf)
    i = int(np.argmax(llf))
    if not np.isfinite(llf[i]):
        return 1.0
    lo = float(lams[max(i - 1, 0)])
    hi = float(lams[min(i + 1, len(lams) - 1)])
    lc = logy - logy.mean()
    s_log = float(logy.sum())
    n_pos = len(yp)

    def neg_llf(lam: float) -> float:
        if lam <= 0.0:
            v = float(np.var(logy))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                v = float(np.var(np.exp(lam * lc))) * np.exp(2 * lam * logy.mean()) / lam**2
        if not np.isfinite(v) or v <= 0.0:
            return np.inf
        return float(-((lam - 1.0) * s_log - 0.5 * n_pos * np.log(v)))

    res = minimize_scalar(neg_llf, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    lam = float(res.x) if res.success and res.fun <= -llf[i] else float(lams[i])
    return float(np.clip(lam, 0.0, 1.0))


def _bc(y: NDArray[np.floating], lam: float) -> NDArray[np.floating]:
    """Forward Box-Cox with `lam = 0` short-circuited to `log`."""
    y = np.maximum(y, _EPS_BOXCOX)
    out: NDArray[np.floating] = np.log(y) if lam == 0.0 else (y**lam - 1) / lam
    return out


def _bc_inv(z: NDArray[np.floating], lam: float) -> NDArray[np.floating]:
    """Inverse Box-Cox with overflow guard for both ``lam = 0`` and ``lam > 0``."""
    if lam == 0.0:
        return np.exp(np.clip(z, -_BC_EXP_CLIP, _BC_EXP_CLIP))  # type: ignore[no-any-return]
    # For lam > 0, (z*lam + 1)^(1/lam) can overflow when z is large
    # and lam is small.  Clip the base to prevent inf.
    base = np.maximum(z * lam + 1, _EPS)
    max_base = np.exp(_BC_EXP_CLIP * lam)  # exp(30 * lam) stays in float64
    return np.minimum(base, max_base) ** (1 / lam)  # type: ignore[no-any-return]


# ── Ridge with Soft-Average GCV ────────────────────────────────────────


def _ridge_sa(
    X: NDArray[np.floating],
    y: NDArray[np.floating],
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    float,
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    """Ridge regression with LOOCV soft-average over 25 log-spaced alphas.

    Under the LSR1 model, this is local linear regression at the boundary
    `u = 1` with bandwidth `h = ∞` (global fit).  The regularization
    `alpha` is selected by LOOCV soft-averaging — a single SVD covers all
    alphas, so the cost is constant in the grid size.

    Returns
    -------
    beta : ndarray, shape (p,)
        Soft-averaged coefficient vector.
    loo : ndarray, shape (n,)
        LWCP-normalized LOO residuals: `e_i^LOO / sqrt(1 + h_ii)`.
        Under LWCP (Fadnavis et al., 2026), this normalization removes
        leverage-dependent heteroscedasticity, producing approximately
        exchangeable scores.  The test-point interval is then scaled by
        `sqrt(1 + h_test)` per horizon to restore the correct variance.
    gcv_min : float
        Minimum GCV across the alpha grid (used for the softmax temperature).
    Vt, s : ndarray
        Right singular vectors and singular values from the single SVD.
    d_avg : ndarray, shape (rank,)
        Soft-averaged spectral filter `s² / (s² + α)`; its sum is the
        effective Ridge degrees of freedom `tr(H)`.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s2, Uty = s**2, U.T @ y
    alphas = np.logspace(_ALPHA_LOG_MIN, _ALPHA_LOG_MAX, _N_ALPHAS)

    # LOOCV for each alpha
    gcv = np.empty(len(alphas))
    for i, a in enumerate(alphas):
        d = s2 / (s2 + a)
        h = (U**2) @ d
        r = y - U @ (d * Uty)
        gcv[i] = np.mean((r / np.maximum(1 - h, _EPS)) ** 2)

    # Softmax weights (temperature = gcv_min)
    gcv_min = float(np.min(gcv))
    log_w = -(gcv - gcv_min) / max(gcv_min, _EPS)
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w /= w.sum()

    # Weighted-average beta and hat-matrix diagonal
    beta = np.zeros(X.shape[1])
    d_avg = np.zeros(len(s))
    for wi, a in zip(w, alphas):
        if wi < _EPS_WEIGHT:
            continue
        d = s2 / (s2 + a)
        beta += wi * (Vt.T @ (d * Uty / np.maximum(s, _EPS)))
        d_avg += wi * d

    # LWCP-normalized LOO residuals (see docstring above).
    residuals = y - X @ beta
    h_avg = (U**2) @ d_avg
    loo_raw = residuals / np.maximum(1 - h_avg, _EPS)
    loo = loo_raw / np.sqrt(np.maximum(1 + h_avg, _EPS))

    return beta, loo, gcv_min, Vt, s, d_avg


# ── Gavish-Donoho 2014 optimal Frobenius shrinkage ─────────────────────


def _optshrink_factor(svd_s: NDArray[np.floating], P: int, n_complete: int) -> float:
    """Gavish-Donoho 2014 optimal Frobenius shrinkage factor from
    pre-computed singular values.

    Returns ``c ∈ (0, 1]`` such that ``L * c`` is the minimax-optimal
    rank-1 Level under the spiked rectangular model.  The singular
    values ``svd_s`` come from ``_rank1_shift``'s SVD of the shifted
    folded matrix — no additional matrix decomposition ("One SVD" principle).

    Falls back to ``1.0`` when the spectrum is degenerate or the top
    singular value is subcritical.
    """
    if svd_s.size < 2 or min(P, n_complete) < 2:
        return 1.0
    sigma_1 = float(svd_s[0])
    if sigma_1 < _EPS:
        return 1.0
    sigma_med = float(np.median(svd_s))
    if sigma_med < _EPS:
        return 1.0
    beta = min(P, n_complete) / max(P, n_complete)
    mu_beta = _mp_median(round(beta, 4))
    sigma_noise = sigma_med / np.sqrt(mu_beta)
    threshold = (1.0 + np.sqrt(beta)) * sigma_noise
    if sigma_1 <= threshold:
        return 1.0
    # Gavish-Donoho 2014 Corollary 1 / SIAM 2017 eq. 3.2:
    #   σ* = (1/√2) · √(A + √(A² − 4βσ⁴))
    A = sigma_1**2 - (1.0 + beta) * sigma_noise**2
    disc = A**2 - 4.0 * beta * sigma_noise**4
    if disc <= 0.0:
        return 1.0
    sigma_star = np.sqrt(A + np.sqrt(disc)) / np.sqrt(2.0)
    return float(np.clip(sigma_star / sigma_1, _EPS, 1.0))


@lru_cache(maxsize=128)
def _mp_median(beta: float) -> float:
    """Median of the Marchenko–Pastur distribution at aspect ratio ``β``.

    The MP density on ``[y_-, y_+]`` with ``y_± = (1 ± √β)²`` is

        ρ(y) = √((y_+ − y)(y − y_-)) / (2π β y),

    and the median ``μ_β`` is the unique value in ``(y_-, y_+)`` whose
    cumulative density equals ``0.5``.  No closed form exists; we solve
    the implicit equation numerically and cache the result per ``β``.

    Used by Gavish–Donoho's median-based noise estimator
    ``σ̂ = σ_med / √μ_β`` (see :func:`_optshrink_rank1`).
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


def _estimate_phi(L_bc: NDArray[np.floating]) -> float:
    """Estimate the trend damping factor from `lag-1 autocorr(diff(L_bc))`.

    Under the LSR1 model, `L ∈ Hölder(2)` so the trend change rate is
    bounded.  `phi = max(rho_1(ΔL), 0)` measures trend persistence:
    `phi > 0` means the trend is self-reinforcing; `phi = 0` means
    mean-reverting or noisy, warranting full damping of the linear
    extrapolation.
    """
    dL = np.diff(L_bc)
    if len(dL) < 5:
        return 0.0
    dL_c = dL - dL.mean()
    c0 = float(np.dot(dL_c, dL_c))
    if c0 < _EPS:
        return 0.0
    c1 = float(np.dot(dL_c[:-1], dL_c[1:]))
    return max(c1 / c0, 0.0)
