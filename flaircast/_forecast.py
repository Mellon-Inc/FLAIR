"""The forecast pipeline.

Public entry points:

- :func:`forecast_many` — many series per call.
- :func:`forecast` — one series.
- :class:`FLAIR` — class wrapper that holds frequency / sample-count /
  seed defaults so users can call ``model.predict(y, horizon)`` in a
  loop without re-passing them.

The pipeline is written once, for a stack of series (see `_stack`);
``forecast`` runs it on a stack of one.  Its steps:

    1. ``_validate_call``             — type / value checks of the shared arguments
       ``_validate_series``           — shape / value checks of a series
       ``_validate_and_clean_exog``   — exog shape checks + NaN impute
    2. ``_prepare``                   — NaN interpolation, support of the forecast,
       ``_select_period``               MDL period selection on the unshifted series,
                                         calendar periods and the periodogram peak
       ``_foreign_cycles``            — cycles that do not fit into that period, taken out
    3. ``_fit``, for series that share the period and the number of cycles:
       ``_rank1_shift``               — location shift where Level × Shape fits best
       ``_optshrink_factor``          — shrinkage of the Level
       ``_estimate_shape``            — frozen Shape
       ``_compute_shape2``            — Shape₂ deseasonalization of the Level
       ``_bc_lambda``, ``_bc``        — Box-Cox transform
       ``_ridge_sa``                  — Level Ridge (with the exogenous columns)
    4. ``_sample``                    — Level paths, phase noise, L × S × (1+ε), clip

Series with fewer than ``_MIN_COMPLETE`` complete cycles of every period
are forecast with ``P = 1`` (the Level Ridge on the raw series), and
series with fewer than ``_MIN_COMPLETE`` points by ``_sample_short``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._constants import (
    _DIFF_TARGET,
    _EPS,
    _EPS_BOXCOX,
    _EPS_SHAPE,
    _GRAM_MIN_REL,
    _LEVEL_NOISE_MODE,
    _MAX_COMPLETE,
    _MIN_COMPLETE,
    _N_ALPHAS,
    _PHASE_NOISE_K,
    _SHIFT_GRID,
    _SHIFT_P1,
)
from ._frequency import _get_period, _get_periods
from ._level import _bc, _bc_inv, _bc_lambda, _optshrink_factor, _ridge_sa
from ._period import _foreign_cycles, _period_candidates, _select_period
from ._shape import _compute_cross_periods, _compute_shape2, _estimate_shape
from ._stack import _BLOCK_ELEMS, Float, Index, Mask, _blocks, _mv, _rank1_residual

# ── Input validation ───────────────────────────────────────────────────


def _validate_call(horizon: int, freq: str, n_samples: int) -> None:
    """Type-check the arguments that every series of a call shares."""
    if not isinstance(freq, str):
        raise TypeError(f"freq must be a string, got {type(freq).__name__}")
    if not isinstance(horizon, (int, np.integer)):
        raise TypeError(f"horizon must be an integer, got {type(horizon).__name__}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not isinstance(n_samples, (int, np.integer)):
        raise TypeError(f"n_samples must be an integer, got {type(n_samples).__name__}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")


def _validate_series(y_raw: ArrayLike) -> NDArray[np.floating]:
    """Return ``y`` as a 1-D float array, after checking its shape and values."""
    y_arr = np.asarray(y_raw, dtype=float)
    if y_arr.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got shape {y_arr.shape}")
    if len(y_arr) == 0:
        raise ValueError("y must not be empty")
    if np.isinf(y_arr).any():
        raise ValueError("y must not contain infinite values")
    return y_arr


def _interp_nan_1d(
    arr: NDArray[np.floating],
    all_nan_fallback: float = 0.0,
) -> NDArray[np.floating]:
    """Linear-interpolate NaNs in a 1-D array.

    Tiered fallback (the same policy used by both ``y`` preprocessing
    and per-column exog cleanup):

    - 2+ valid values  →  linear interpolation against the index axis
    - 1 valid value    →  fill with that single value
    - 0 valid values   →  fill with ``all_nan_fallback``

    The ``all_nan_fallback`` parameter is the only thing that varies
    between consumers: ``y`` and ``X_hist`` use ``0.0`` (no useful
    boundary information), while ``X_future`` columns use the last
    valid ``X_hist`` value of the same column (one-step persistence).
    """
    out: NDArray[np.floating] = arr.copy()
    nan_mask = np.isnan(out)
    if not nan_mask.any():
        return out
    valid = ~nan_mask
    n_valid = int(valid.sum())
    if n_valid >= 2:
        idx = np.arange(len(out))
        out[nan_mask] = np.interp(idx[nan_mask], idx[valid], out[valid])
    elif n_valid == 1:
        out[nan_mask] = out[valid][0]
    else:
        out[:] = all_nan_fallback
    return out


def _validate_and_clean_exog(
    X_hist: ArrayLike | None,
    X_future: ArrayLike | None,
    n: int,
    horizon: int,
) -> tuple[NDArray[np.floating] | None, NDArray[np.floating] | None, int]:
    """Validate exogenous arrays and interpolate NaNs column by column.

    Returns ``(X_hist_arr, X_future_arr, n_exog)``.  When neither array
    is provided, returns ``(None, None, 0)``.

    NaN policy (column-wise, mirrors the y-side ``_interp_nan_1d``):

    - For each column of ``X_hist`` we linear-interpolate over the
      column index axis (matching the y-side interpolation).
    - For each column of ``X_future`` we likewise interpolate when the
      column has at least one valid value, but if the entire future
      column is NaN we forward-fill with the *last valid X_hist value*
      of that column rather than 0 — a one-step persistence assumption,
      which is more physical than zeroing an unknown covariate.
    """
    has_exog = X_hist is not None or X_future is not None
    if not has_exog:
        return None, None, 0

    if X_hist is None or X_future is None:
        raise ValueError("X_hist and X_future must be provided together")

    X_hist_arr = np.asarray(X_hist, dtype=float).copy()
    X_future_arr = np.asarray(X_future, dtype=float).copy()
    if X_hist_arr.ndim == 1:
        X_hist_arr = X_hist_arr[:, np.newaxis]
    if X_future_arr.ndim == 1:
        X_future_arr = X_future_arr[:, np.newaxis]
    if X_hist_arr.ndim != 2:
        raise ValueError(f"X_hist must be 1D or 2D, got shape {X_hist_arr.shape}")
    if X_future_arr.ndim != 2:
        raise ValueError(f"X_future must be 1D or 2D, got shape {X_future_arr.shape}")
    if X_hist_arr.shape[0] != n:
        raise ValueError(f"X_hist length ({X_hist_arr.shape[0]}) must match y length ({n})")
    if X_future_arr.shape[0] != horizon:
        raise ValueError(
            f"X_future length ({X_future_arr.shape[0]}) must match horizon ({horizon})"
        )
    if X_hist_arr.shape[1] != X_future_arr.shape[1]:
        raise ValueError(
            f"X_hist columns ({X_hist_arr.shape[1]}) must match "
            f"X_future columns ({X_future_arr.shape[1]})"
        )

    if np.isinf(X_hist_arr).any() or np.isinf(X_future_arr).any():
        raise ValueError("X_hist and X_future must not contain infinite values")

    n_exog = X_hist_arr.shape[1]
    hist_has_nan = bool(np.isnan(X_hist_arr).any())
    future_has_nan = bool(np.isnan(X_future_arr).any())
    if hist_has_nan or future_has_nan:
        for j in range(n_exog):
            X_hist_arr[:, j] = _interp_nan_1d(X_hist_arr[:, j])
            # X_hist_arr[:, j] is now NaN-free; use its last value as
            # the all-NaN fallback for the matching X_future column.
            X_future_arr[:, j] = _interp_nan_1d(
                X_future_arr[:, j],
                all_nan_fallback=float(X_hist_arr[-1, j]),
            )

    return X_hist_arr, X_future_arr, n_exog


# ── Whole-series statistics and the period (series of equal length) ────


def _spread(Y: Float) -> Float:
    """Scale of each series: its std, or ``max(|mean|, 1)`` for a constant one."""
    scale = np.std(Y, axis=1)
    flat = ~np.isfinite(scale) | (scale < _EPS)
    if flat.any():
        scale = np.where(flat, np.maximum(np.abs(np.mean(Y, axis=1)), 1.0), scale)
    return scale  # type: ignore[no-any-return]


class _Prep(NamedTuple):
    """What the pipeline takes from whole series, one entry per series."""

    Y: Float  # the series with NaNs interpolated, (series, n)
    P: Index  # selected period
    scale: Float
    y_min: Float
    y_floor: Float  # plausible support of the forecast: [y_floor, clip_hi]
    clip_hi: Float
    is_int: Mask  # integer-valued observations (count data)
    cyc: Float  # forecast of the cycles taken out of ``Y``, (series, horizon)


def _prepare(Y: Float, horizon: int, candidates: list[int], exog: Mask) -> _Prep:
    """NaN interpolation, the support of the forecast, and MDL period selection.

    The support is, above, the recent-window maximum plus the recent
    range; below, 0 for non-negative series and otherwise the lower of the
    global minimum and the recent minimum minus the recent range, so a
    declining series is not pinned at its past minimum.  Non-negative series
    keep the physical floor at 0, not at the observed minimum.  Series that
    already take negative values get the mirror image of the upper bound,
    but never a floor above their global minimum (old negatives with a
    recent positive window must not tighten the support).  The recent-window
    range floor is ``_EPS_SHAPE`` (scale-free), which pins near-constant
    tails to their historical value instead of inheriting a spurious ±1
    margin.  A series without an observation in the recent window has no
    bounds.

    The period is selected on the unshifted series (the location shift
    must not decide the period).  Cycles that do not fit into it are then
    taken out of the series (`_foreign_cycles`) and added back to the
    forecast, so the later steps never see them.  Series with exogenous
    variables (``exog``) keep theirs: a cycle there may be the effect of a
    variable, and only the Level equation knows its future.
    """
    n = Y.shape[1]
    rec = slice(n - min(max(horizon * 2, _PHASE_NOISE_K), n), n)
    nan = np.isnan(Y)
    if nan.any():
        # Bounds and the integer test come from the observed values only.
        y_hi = np.max(np.where(nan[:, rec], -np.inf, Y[:, rec]), axis=1)
        y_lo = np.min(np.where(nan[:, rec], np.inf, Y[:, rec]), axis=1)
        y_min_obs = np.min(np.where(nan, np.inf, Y), axis=1)
        is_int = np.all((np.round(Y) == Y) | nan, axis=1) & ~nan.all(axis=1)
        Y = Y.copy()
        for r in np.flatnonzero(nan.any(axis=1)).tolist():
            Y[r] = _interp_nan_1d(Y[r])
        y_min = np.min(Y, axis=1)
    else:
        y_hi = np.max(Y[:, rec], axis=1)
        y_lo = np.min(Y[:, rec], axis=1)
        y_min = y_min_obs = np.min(Y, axis=1)
        is_int = np.all(np.round(Y) == Y, axis=1)
    y_range = np.maximum(y_hi - y_lo, _EPS_SHAPE)
    y_floor = np.where(y_min_obs >= 0.0, 0.0, np.minimum(y_lo - y_range, y_min_obs))
    clip_hi = y_hi + y_range
    unobserved = y_hi == -np.inf
    if unobserved.any():
        y_floor[unobserved], clip_hi[unobserved] = -np.inf, np.inf
    P = _select_period(Y, candidates)
    cyc = np.zeros((len(Y), horizon))
    r = np.flatnonzero(~exog)
    if len(r):
        past, cyc[r] = _foreign_cycles(Y[r], P[r], candidates, horizon)
        hit = past.any(axis=1)
        r = r[hit]
        Y = Y.copy()
        Y[r] -= past[hit]
        y_min[r] = np.min(Y[r], axis=1)
    return _Prep(Y, P, _spread(Y), y_min, y_floor, clip_hi, is_int, cyc)


# ── Location shift ─────────────────────────────────────────────────────


def _rank1_shift(tail: Float, scale: Float, y_min: Float, P: int) -> tuple[Float, Float | None]:
    """Choose the location shift under which ``Level × Shape`` fits best.

    ``Level × Shape`` says the folded ``P × n_c`` matrix is rank one.  A
    location shift ``k`` moves the data between a multiplicative reading
    (``k`` near 0) and an additive one (large ``k``: a rank-one fit of
    ``L + S + k`` improves as ``k`` grows).  The shift is chosen from
    ``max(c · std(y) − min(y), 0)`` for ``c`` in ``_SHIFT_GRID`` as the
    one with the smallest rank-one residual; ties go to the smallest
    shift.  Every candidate scales with the data, so the chosen shift
    for ``a · y`` is ``a`` times the shift for ``y`` (except for a
    constant series, whose scale falls back to ``max(|mean|, 1)``).

    Without a folded matrix (``P = 1``) the shift is
    ``max(_SHIFT_P1 · std(y) − min(y), 0)``.

    ``tail`` holds the last ``n_c · P`` values of every series; ``scale``
    and ``y_min`` are the std and the minimum of the whole series.  Returns
    ``(k, singular values at k)``; the singular values (largest first) are
    ``None`` when no folded matrix was used.
    """
    if P == 1:
        return np.maximum(_SHIFT_P1 * scale - y_min, 0.0), None
    B = tail.shape[0]
    nc = tail.shape[1] // P
    grid = np.array(_SHIFT_GRID)
    cand = np.sort(np.maximum(grid[None, :] * scale[:, None] - y_min[:, None], 0.0), axis=1)
    # The rank-one residual is ``‖A‖_F² − σ₁²`` with ``A = base + k``.  Both
    # follow from the Gram matrix on the smaller side, which is quadratic
    # in ``k``, so one product serves every candidate shift.
    # The product is formed after the smallest shift, so its entries are of
    # the order of the series' spread and not of its (possibly huge) offset.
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

    # Only the largest eigenvalue of a candidate's Gram matrix is needed to
    # score it; the whole spectrum is computed for the chosen shift alone.
    best_k = np.zeros(B)
    best_eig = np.zeros((B, q))
    min_rel = np.full(B, np.inf)
    for sl in _blocks(B, len(grid) * q * q, _BLOCK_ELEMS * 4):
        dd = d[sl, :, None, None]
        gram = gram0[sl, None] + dd * cross[sl, None] + (dd * dd * m)
        b = gram.shape[0]
        trace = np.trace(gram, axis1=2, axis2=3)
        rss1 = _rank1_residual(gram.reshape(-1, q, q)).reshape(b, len(grid))
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(trace > 0, rss1 / trace, 0.0)
        min_rel[sl] = rel.min(axis=1)
        b_rss = np.full(b, np.inf)
        b_j = np.zeros(b, dtype=np.intp)
        for j in range(len(grid)):
            upd = rss1[:, j] < b_rss * (1 - 1e-9)
            b_rss = np.where(upd, rss1[:, j], b_rss)
            b_j = np.where(upd, j, b_j)
        best_k[sl] = cand[sl][np.arange(b), b_j]
        best_eig[sl] = np.linalg.eigvalsh(gram[np.arange(b), b_j])

    # The Gram matrix squares the data, so a residual below about
    # ``sqrt(eps)`` of the total energy is rounding noise there (e.g. a
    # large offset with a small seasonal signal).  Score with the SVD.
    low = np.flatnonzero(min_rel < _GRAM_MIN_REL)
    if len(low):
        base = tail[low].reshape(len(low), nc, P).transpose(0, 2, 1)
        b_rss = np.full(len(low), np.inf)
        for j in range(len(grid)):
            s = np.linalg.svd(base + cand[low, j, None, None], compute_uv=False)
            rss1 = np.sum(s[:, 1:] ** 2, axis=1)
            upd = rss1 < b_rss * (1 - 1e-9)
            b_rss = np.where(upd, rss1, b_rss)
            best_k[low[upd]] = cand[low[upd], j]
            best_eig[low[upd]] = (s[upd] ** 2)[:, ::-1]
    return best_k, np.sqrt(np.clip(best_eig[:, ::-1], 0.0, None))


# ── Fit: every step that does not draw random numbers ──────────────────


class _Fit(NamedTuple):
    """Fitted quantities of a stack of series with one period and one number of cycles."""

    P: int
    nc: int
    m: int  # forecast cycles, ceil(horizon / P)
    max_cp: int  # cross-period lag of the Level Ridge (0: none)
    nu: int  # Student-t degrees of freedom of the Level noise
    k: Float  # location shift
    S: Float  # frozen Shape, (series, phase)
    S2f: Float | None  # Shape₂ of the forecast cycles, (series, m)
    lam: Float  # Box-Cox lambda
    last_L: Float  # last Box-Cox Level; the Ridge works on the Level minus it
    beta: Float  # Level equation: intercept, lag 1, [cross-period lag], [exog]
    drift: Float | None  # exogenous contribution to the forecast cycles, (series, m)
    h_test: Float  # LWCP leverages of the forecast cycles, (series, m)
    L_hist: Float  # last Levels the recursion starts from
    pool: Float | None  # unit LOO residuals to bootstrap from (None: Student-t)
    sigma2: Float  # Level noise variance
    R: Float | None  # phase-noise residuals, (series, cycle, phase)


def _fit(
    P: int,
    secondary: tuple[int, ...],
    period: int,
    tail: Float,
    scale: Float,
    y_min: Float,
    horizon: int,
    X_hist: Float | None = None,
    X_future: Float | None = None,
) -> _Fit:
    """Level × Shape decomposition and the Level Ridge of a stack of series.

    ``tail`` is ``(series, n_c · P)``: the last ``n_c`` complete cycles of
    series that share the period ``P``.  ``X_hist`` (``(series, n_c · P, k)``)
    and ``X_future`` (``(series, horizon, k)``) are the exogenous variables.
    """
    B = tail.shape[0]
    nc = tail.shape[1] // P
    m = int(np.ceil(horizon / P))

    # Location shift for the final P: the one under which the folded
    # matrix is closest to rank one, i.e. where ``Level x Shape`` holds
    # best.  A truly multiplicative series keeps a shift near zero; an
    # additive seasonal pattern prefers a large shift (the additive limit).
    k, sv = _rank1_shift(tail, scale, y_min, P)

    # Period-folded matrix (series, cycle, phase) and the Level, its cycle totals.
    M = (tail + k[:, None]).reshape(B, nc, P)
    L_raw = M.sum(axis=2)
    # Gavish-Donoho 2014 optimal Frobenius shrinkage of the rank-1
    # singular value, reusing the singular values that the shift selection
    # already computed (no further decomposition).  L is collinear with σ₁v₁,
    # so the scalar shrinkage factor applies directly.  L_raw is kept for
    # the phase-noise residuals (using the shrunk L would bias the residual
    # matrix positive).
    L = L_raw if sv is None else L_raw * _optshrink_factor(sv, P, nc)[:, None]

    # Frozen Shape.  With P = 1 every proportion is 1, and so is the Shape.
    S = np.ones((B, 1)) if P == 1 else _estimate_shape(M, L_raw)

    # Cross-period lag and Shape₂ deseasonalization of the Level.
    cross_periods, max_cp = _compute_cross_periods(list(secondary), P, period, nc)
    cp_main = cross_periods[0] if cross_periods else 0
    S2f = None
    L_work = L
    if cp_main >= 2 and nc // cp_main >= 2:
        S2, _ = _compute_shape2(L, cp_main)
        L_work = L / np.maximum(S2[:, np.arange(nc) % cp_main], _EPS)
        S2f = S2[:, (nc + np.arange(m)) % cp_main]

    # Box-Cox transform + innovation centering on the deseasonalized Level.
    lam = _bc_lambda(L_work)
    L_bc = _bc(L_work, lam)
    last_L = L_bc[:, -1]
    L_innov = L_bc - last_L[:, None]

    # Level equation: with ``s`` the cross-period lag,
    #     ``ΔL_t = a − δ L_{t−1} + γ (L_{t−s} − L_{t−1})``  (+ ``θ Δx_t + φ x_{t−1}``).
    # The Ridge shrinks ``δ`` and ``γ`` to zero, i.e. to a random walk.  There
    # is no regressor in time: a slope read off the history is one more
    # estimate to extrapolate, and it costs accuracy at long horizons.
    start = max(1, max_cp) if max_cp >= 2 else 1
    if nc - start < _MIN_COMPLETE and max_cp >= 2:
        max_cp = 0
        start = 1
    n_train = nc - start
    nf = 2 + (1 if max_cp >= 2 else 0)
    kx = 0 if X_hist is None else 2 * X_hist.shape[2]
    X = np.empty((B, n_train, nf + kx))
    X[:, :, 0] = 1.0
    is_diff = _DIFF_TARGET
    lag1 = L_innov[:, start - 1 : -1]
    if is_diff:
        y_t = np.diff(L_innov[:, start - 1 :], axis=1)
        X[:, :, 1] = -lag1
    else:
        y_t = np.ascontiguousarray(L_innov[:, start:])
        X[:, :, 1] = lag1
    if max_cp >= 2:
        X[:, :, 2] = L_innov[:, start - max_cp : nc - max_cp] - (lag1 if is_diff else 0.0)
    X_fut = None
    if X_hist is not None and X_future is not None:
        # Exogenous variables live on the Level's time grid: the mean of each
        # cycle (intra-cycle variation is dropped by design), z-scored with
        # the statistics of the training cycles.  Each enters by its change
        # from the cycle before and by its previous value: the error-correction
        # form of a regression of the Level on the variables.  The change alone
        # is enough for a Level that wanders (``δ = 0``); the previous value
        # keeps the effect in place where the Level returns to its mean.
        X_lev = X_hist.reshape(B, nc, P, kx // 2).mean(axis=2)
        X_fut = np.empty((B, m, kx // 2))
        for j in range(m):
            X_fut[:, j] = X_future[:, j * P : min((j + 1) * P, horizon)].mean(axis=1)
        mu = X_lev[:, start:].mean(axis=1)
        sd = X_lev[:, start:].std(axis=1)
        sd = np.where(sd < _EPS, 1.0, sd)
        Z = (np.concatenate([X_lev, X_fut], axis=1) - mu[:, None]) / sd[:, None]
        Z = np.concatenate([np.diff(Z, axis=1), Z[:, :-1]], axis=2)
        X[:, :, nf:] = Z[:, start - 1 : nc - 1]
        X_fut = Z[:, nc - 1 :]

    # Single Ridge fit (LOOCV soft-average + LWCP normalization).
    p = nf + kx
    rank = min(n_train, p)
    beta = np.empty((B, p))
    loo = np.empty((B, n_train))
    Vt = np.empty((B, rank, p))
    s = np.empty((B, rank))
    d_avg = np.empty((B, rank))
    for sl in _blocks(B, n_train * _N_ALPHAS):
        beta[sl], loo[sl], Vt[sl], s[sl], d_avg[sl] = _ridge_sa(X[sl], y_t[sl])
    used = np.ones((B, nf - 1), dtype=bool)
    if is_diff:
        # ``δ, γ ≥ 0``: a lag that comes out negative is dropped and the Ridge
        # solved again.  Setting its coefficient to zero alone would leave
        # the others at values fitted next to it: a Level that oscillates out
        # of step with the season lag has ``γ ≪ 0`` and a ``δ`` far too large.
        for _ in range(nf - 1):
            bad = used & (beta[:, 1:nf] < 0.0)
            r = np.flatnonzero(bad.any(axis=1))
            if len(r) == 0:
                break
            used &= ~bad
            X[r, :, 1:nf] *= used[r, None, :]
            for sl in _blocks(len(r), n_train * _N_ALPHAS):
                q = r[sl]
                beta[q], loo[q], Vt[q], s[q], d_avg[q] = _ridge_sa(X[q], y_t[q])
        # Keep ``δ, γ ≥ 0`` and ``δ/2 + γ ≤ 1``.  The weights of the two lags,
        # ``1 − δ − γ`` and ``γ``, then have absolute values that sum to at
        # most one, so the recursion cannot explode.  A Level that alternates
        # has ``δ > 1``.  Then write the equation in the lags themselves.
        delta = np.clip(beta[:, 1], 0.0, 2.0)
        beta[:, 1] = 1.0 - delta
        if max_cp >= 2:
            beta[:, 2] = np.clip(beta[:, 2], 0.0, 1.0 - delta / 2.0)
            beta[:, 1] -= beta[:, 2]
    drift = None if X_fut is None else _mv(X_fut, beta[:, nf:])

    # Per-horizon LWCP leverages projected through the Ridge SVD, along the
    # point path, as the lag features become themselves predicted values.
    hist = max(1, max_cp)
    Lp = np.concatenate([L_innov[:, nc - hist :], np.zeros((B, m))], axis=1)
    h_test = np.empty((B, m))
    proj = Vt / np.maximum(s, _EPS)[:, :, None]
    x_j = np.zeros((B, p))
    x_j[:, 0] = 1.0
    for jj in range(m):
        ti = hist + jj
        pred = beta[:, 0] + beta[:, 1] * Lp[:, ti - 1]
        if max_cp >= 2:
            pred = pred + beta[:, 2] * Lp[:, ti - max_cp]
        if drift is not None and X_fut is not None:
            pred = pred + drift[:, jj]
            x_j[:, nf:] = X_fut[:, jj]
        Lp[:, ti] = pred
        x_j[:, 1] = -Lp[:, ti - 1] if is_diff else Lp[:, ti - 1]
        if max_cp >= 2:
            x_j[:, 2] = Lp[:, ti - max_cp] - (Lp[:, ti - 1] if is_diff else 0.0)
        x_j[:, 1:nf] *= used
        u = _mv(proj, x_j)
        h_test[:, jj] = np.sum(u**2 * d_avg, axis=1)
    h_test = np.clip(h_test, 0.0, 10.0)

    # Level noise.  Default: empirical bootstrap from the LWCP-normalized
    # LOO residuals (one-step-ahead predictive errors), which preserves the
    # skew and kurtosis a parametric Student-t would smooth away.  The
    # mean-subtracted unit residuals have Var = 1, so the noise is scaled by
    # the variance (not the second moment) of the residuals.  With a pool
    # too small to bootstrap (fewer than 4), Student-t with ν = n_train − p
    # gives the standard Bayesian-Ridge predictive distribution.
    pool = None
    if _LEVEL_NOISE_MODE == "bootstrap" and n_train >= 4:
        loo_std = np.maximum(np.std(loo, axis=1), _EPS)
        pool = (loo - np.mean(loo, axis=1)[:, None]) / loo_std[:, None]
        sigma2 = np.var(loo, axis=1)
    else:
        sigma2 = np.mean(loo**2, axis=1)

    # Phase noise: ``R = (observed − fitted) / max(|fitted|, τ)`` over the
    # last cycles captures phase-specific multiplicative noise.  The
    # denominator is clamped at ``τ = 0.1 · median(|fitted|)`` — a robust
    # scale-aware floor that prevents relative residuals from exploding
    # when a cell is near zero (sparse count data, low-phase peaks).
    R = None
    if P > 1:
        K_r = min(_PHASE_NOISE_K, nc)
        fitted = S[:, None, :] * L_raw[:, nc - K_r :, None]
        fr = np.abs(fitted)
        flat = fr.reshape(B, -1)
        clamp = np.maximum(np.median(flat, axis=1) * 0.1, _EPS_BOXCOX)
        for b in np.flatnonzero(~(flat > _EPS).all(axis=1)).tolist():
            vals = flat[b][flat[b] > _EPS]
            clamp[b] = max(float(np.median(vals)) * 0.1, _EPS_BOXCOX) if len(vals) else _EPS_BOXCOX
        R = (M[:, nc - K_r :, :] - fitted) / np.maximum(fr, clamp[:, None, None])
        # Centre each phase's residuals.  Any per-phase offset left in R is
        # Shape information (the average Shape of the last ``K_r`` cycles
        # minus the frozen Shape), and keeping it would let the noise layer
        # put a ``K_r``-cycle Shape back into the forecast, undoing the
        # choice of ``K`` in ``_estimate_shape``.  The noise layer only
        # carries spread around the frozen Shape.
        if K_r >= 2:
            R = R - R.mean(axis=1, keepdims=True)

    return _Fit(
        P=P,
        nc=nc,
        m=m,
        max_cp=max_cp,
        nu=max(n_train - nf, 3),  # floor at 3 for stability
        k=k,
        S=S,
        S2f=S2f,
        lam=lam,
        last_L=last_L,
        beta=beta,
        drift=drift,
        h_test=h_test,
        L_hist=L_innov[:, nc - hist :],
        pool=pool,
        sigma2=sigma2,
        R=R,
    )


# ── Sample: the steps that draw random numbers ─────────────────────────


def _sample(
    fit: _Fit,
    rows: slice,
    y_floor: Float,
    clip_hi: Float,
    is_int: Mask,
    seeds: list[int | None],
    horizon: int,
    n_samples: int,
    rs: np.random.RandomState,
    cyc: Float,
) -> Float:
    """Sample paths of the given rows of a fit, ``(series, n_samples, horizon)``.

    Level paths by recursion on the Ridge, inverse Box-Cox, Shape₂, then
    ``Level × Shape × (1 + phase noise)`` minus the location shift, plus the
    cycles taken out of the series (``cyc``), clipped to the plausible support.
    """
    P, m, max_cp = fit.P, fit.m, fit.max_cp
    beta, h_test, L_hist = (
        fit.beta[rows],
        fit.h_test[rows],
        fit.L_hist[rows],
    )
    B = beta.shape[0]
    K_r = min(_PHASE_NOISE_K, fit.nc)

    # Random draws: one stream per series, so a forecast does not depend on
    # the stack.  Level noise first, then one historical cycle per sample
    # path for the phase noise.
    noise = np.empty((B, n_samples, m))
    col = np.empty((B, n_samples), dtype=np.intp)
    pool = None if fit.pool is None else fit.pool[rows]
    for b in range(B):
        rs.seed(seeds[b])
        if pool is not None:
            noise[b] = rs.choice(pool[b], size=n_samples * m, replace=True).reshape(n_samples, m)
        else:
            noise[b] = rs.standard_t(df=fit.nu, size=(n_samples, m))
        if P > 1:
            col[b] = rs.randint(0, K_r, size=n_samples)
    noise *= np.sqrt(fit.sigma2[rows, None] * (1.0 + h_test))[:, None, :]

    # Recursive Level paths.
    Lf = np.empty((B, n_samples, m))
    drift = None if fit.drift is None else fit.drift[rows]
    hist = L_hist.shape[1]
    for jj in range(m):
        last = Lf[:, :, jj - 1] if jj >= 1 else L_hist[:, -1:]
        pred = beta[:, 0, None] + beta[:, 1, None] * last
        if max_cp >= 2:
            lag = Lf[:, :, jj - max_cp] if jj >= max_cp else L_hist[:, hist + jj - max_cp, None]
            pred = pred + beta[:, 2, None] * lag
        if drift is not None:
            pred = pred + drift[:, jj, None]
        Lf[:, :, jj] = pred + noise[:, :, jj]

    # Inverse Box-Cox + re-seasonalize via Shape₂.
    L_hat = _bc_inv(Lf + fit.last_L[rows, None, None], fit.lam[rows])
    if fit.S2f is not None:
        L_hat = L_hat * fit.S2f[rows, None, :]

    k = fit.k[rows]
    if fit.R is None:
        # P = 1: the Shape and (1 + phase noise) are exactly 1.
        samples = L_hat[:, :, :horizon] - k[:, None, None]
    else:
        # Scenario-coherent phase noise: each sample path reuses one
        # historical cycle across every forecast step ("history repeats
        # cycle ``col``") rather than mixing cycles within a path.
        step = np.arange(horizon) // P
        phase = np.arange(horizon) % P
        pn = fit.R[rows][np.arange(B)[:, None, None], col[:, :, None], phase[None, None, :]]
        # Horizon-adaptive deflation.  The Level paths already widen with
        # the horizon via ``sqrt(1 + h_test)``; phase noise at full
        # historical magnitude would compound with it and over-disperse the
        # tails.  Dividing by ``sqrt(1 + h_test)`` leaves the total spread
        # growing at the rate set by the LWCP leverages alone.
        pn = pn * (1.0 / np.sqrt(1.0 + h_test[:, step]))[:, None, :]
        shape = fit.S[rows][:, phase][:, None, :]
        samples = L_hat[:, :, step] * shape * (1 + pn) - k[:, None, None]

    samples += cyc[:, None, :]

    # Clip to the plausible support (see ``_prepare``).  The upper bound
    # prevents unbounded extrapolation from Box-Cox inverse overflow.
    samples = np.clip(samples, y_floor[:, None, None], clip_hi[:, None, None])
    # Integer snap for strictly integer-valued observations (count data):
    # observations and forecasts must live in the same ambient space.
    if is_int.all():
        samples = np.round(samples)
    elif is_int.any():
        samples[is_int] = np.round(samples[is_int])
    # Post-hoc Student-t shrinkage toward the median — only meaningful for
    # the parametric Student-t noise mode.  Empirical bootstrap samples
    # already have unit variance by construction.
    if _LEVEL_NOISE_MODE == "t" and fit.nu < 50:
        shrink = np.sqrt(max(fit.nu - 2.0, 0.5) / fit.nu)
        med = np.median(samples, axis=1, keepdims=True)
        samples = med + shrink * (samples - med)
    # Map residual NaN/inf to the clip bounds rather than zero so overflow
    # samples stay at the edge of historical support.
    if not np.isfinite(samples).all():
        for b in np.flatnonzero(~np.isfinite(samples).all(axis=(1, 2))).tolist():
            hi = float(clip_hi[b]) if np.isfinite(clip_hi[b]) else 0.0
            samples[b] = np.nan_to_num(samples[b], nan=0.0, posinf=hi, neginf=0.0)
    return samples


def _sample_short(
    Y: Float,
    horizon: int,
    n_samples: int,
    seeds: list[int | None],
    rs: np.random.RandomState,
) -> Float:
    """Forecast of series with fewer than ``_MIN_COMPLETE`` points.

    There is nothing to fit: the last value, with Gaussian noise of the
    spread of the differences (1 for a single point).
    """
    B, n = Y.shape
    if np.isnan(Y).any():
        Y = np.stack([_interp_nan_1d(y) for y in Y])
    k, _ = _rank1_shift(Y, _spread(Y), np.min(Y, axis=1), 1)
    Yk = Y + k[:, None]
    fc = np.repeat((Yk[:, -1] - k)[:, None], horizon, axis=1)
    sigma = np.std(np.diff(Yk, axis=1), axis=1) if n > 1 else np.ones(B)
    sigma = np.where(sigma < _EPS_SHAPE, _EPS_SHAPE, sigma)
    samples = np.empty((B, n_samples, horizon))
    for b in range(B):
        rs.seed(seeds[b])
        samples[b] = fc[b] + rs.normal(0, sigma[b], (n_samples, horizon))
    centre = fc.mean(axis=1)
    lo, hi = centre - sigma * 10, centre + sigma * 10
    return np.clip(samples, lo[:, None, None], hi[:, None, None])  # type: ignore[no-any-return]


# ── Public entry points ────────────────────────────────────────────────


def forecast_many(
    ys: Sequence[ArrayLike],
    horizon: int,
    freq: str,
    n_samples: int = 200,
    seeds: Sequence[int | None] | int | None = None,
    X_hist: Sequence[ArrayLike | None] | None = None,
    X_future: Sequence[ArrayLike | None] | None = None,
) -> list[NDArray[np.floating]]:
    """Generate probabilistic forecasts for many univariate time series.

    The series are forecast independently: ``out[i]`` is what
    :func:`forecast` returns for ``ys[i]`` with ``seeds[i]`` (and
    ``X_hist[i]``, ``X_future[i]``), and it does not depend on which other
    series are in the call.  One call for many series is much faster than
    one call per series, most of all for short series.

    Parameters
    ----------
    ys : sequence of array-like
        The series; lengths may differ.
    horizon, freq, n_samples
        As in :func:`forecast`, shared by all series.
    seeds : sequence of int or None, int or None
        One seed per series, or one value used for every series.
    X_hist, X_future : sequence of array-like or None, optional
        Exogenous variables as in :func:`forecast`, one entry per series
        (``None`` for a series without).  Must be provided together.

    Returns
    -------
    list of ndarray, each of shape (n_samples, horizon)
        Probabilistic forecast sample paths of every series.
    """
    _validate_call(horizon, freq, n_samples)
    arrs = [_validate_series(y) for y in ys]
    N = len(arrs)
    if seeds is None or isinstance(seeds, (int, np.integer)):
        seed_list: list[int | None] = [seeds] * N  # type: ignore[list-item]
    else:
        seed_list = list(seeds)
        if len(seed_list) != N:
            raise ValueError(f"seeds has {len(seed_list)} entries for {N} series")
    if (X_hist is None) != (X_future is None):
        raise ValueError("X_hist and X_future must be provided together")
    x_hist: list[Float | None] = [None] * N
    x_future: list[Float | None] = [None] * N
    n_exog = np.zeros(N, dtype=np.intp)
    if X_hist is not None and X_future is not None:
        if len(X_hist) != N or len(X_future) != N:
            raise ValueError(
                f"X_hist and X_future have {len(X_hist)} and {len(X_future)} entries "
                f"for {N} series"
            )
        for i, (xh, xf) in enumerate(zip(X_hist, X_future)):
            x_hist[i], x_future[i], n_exog[i] = _validate_and_clean_exog(
                xh, xf, len(arrs[i]), horizon
            )

    out: list[NDArray[np.floating] | None] = [None] * N
    rs = np.random.RandomState(0)  # re-seeded for every series
    period = _get_period(freq)
    cal = _get_periods(freq)
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, a in enumerate(arrs):
        by_len[len(a)].append(i)

    # Series of equal length share period selection.  They are then grouped
    # by what fixes the shapes of the remaining steps: the period, the
    # secondary periods, the number of cycles and of exogenous variables.
    Group = tuple[int, tuple[int, ...], int, int]
    groups: dict[Group, list[tuple[NDArray[Any], ...]]] = defaultdict(list)
    for n, members in by_len.items():
        if n < _MIN_COMPLETE:
            Y = np.stack([arrs[i] for i in members])
            short = _sample_short(Y, horizon, n_samples, [seed_list[i] for i in members], rs)
            for b, i in enumerate(members):
                out[i] = short[b]
            continue
        candidates = _period_candidates(n, period, cal)
        for bl in _blocks(len(members), n, _BLOCK_ELEMS * 4):
            sub = np.array(members[bl], dtype=np.intp)
            kx = n_exog[sub]
            stack = np.stack([arrs[i] for i in sub.tolist()])
            prep = _prepare(stack, horizon, candidates, kx > 0)
            for P, k in sorted(set(zip(prep.P.tolist(), kx.tolist()))):
                rows = np.flatnonzero((prep.P == P) & (kx == k))
                # A period found next to calendar candidates keeps only the
                # calendar periods it divides, so cross-period lags stay
                # whole cycles.
                secondary = tuple(
                    p for p in cal if p > P and candidates and (P in candidates or p % P == 0)
                )
                n_complete = n // P
                if P > 1:
                    # Ridge DoF guard.  The Level Ridge LOOCV is stable when
                    # the max leverage ``h_ii ≤ 0.5``, which requires
                    # ``n_train ≥ 2p`` for ``p`` Ridge features (intercept +
                    # lag-1 + optional cross-period lag + two per exogenous
                    # variable); two more
                    # cycles are asked for as a margin.  With fewer complete
                    # cycles the LOOCV residuals are dominated by leverage and
                    # the predictive intervals blow up, so the series is
                    # forecast without a period.
                    _, max_cp = _compute_cross_periods(list(secondary), P, period, n_complete)
                    start = max_cp if max_cp >= 2 else 1
                    if n_complete - start < 2 * (3 + (1 if max_cp >= 2 else 0) + 2 * k):
                        P, secondary, n_complete = 1, (), n
                # Cap the cycles (memory / runtime guard).
                nc = min(n_complete, _MAX_COMPLETE)
                cols = (sub, prep.Y[:, n - nc * P :], *prep[2:])
                groups[(P, secondary, nc, k)].append(tuple(c[rows] for c in cols))

    for (P, secondary, nc, k), parts in groups.items():
        if len(parts) > 1:
            parts = [tuple(np.concatenate(c) for c in zip(*parts))]
        idx, tail, scale, y_min, y_floor, clip_hi, is_int, cyc = parts[0]
        m = int(np.ceil(horizon / P))
        for fl in _blocks(len(idx), nc * P * (1 + k), _BLOCK_ELEMS * 2):
            ids = idx[fl].tolist()
            XH = XF = None
            if k:
                XH = np.stack([x_hist[i][-(nc * P) :] for i in ids])  # type: ignore[index]
                XF = np.stack([x_future[i] for i in ids])  # type: ignore[misc]
            fit = _fit(P, secondary, period, tail[fl], scale[fl], y_min[fl], horizon, XH, XF)
            lo, hi, snap, cy = y_floor[fl], clip_hi[fl], is_int[fl], cyc[fl]
            for sl in _blocks(len(ids), n_samples * max(horizon, m)):
                sids = ids[sl]
                sseeds = [seed_list[i] for i in sids]
                samples = _sample(
                    fit, sl, lo[sl], hi[sl], snap[sl], sseeds, horizon, n_samples, rs, cy[sl]
                )
                for b, i in enumerate(sids):
                    out[i] = samples[b]
    return out  # type: ignore[return-value]


def forecast(
    y_raw: ArrayLike,
    horizon: int,
    freq: str,
    n_samples: int = 200,
    seed: int | None = None,
    X_hist: ArrayLike | None = None,
    X_future: ArrayLike | None = None,
) -> NDArray[np.floating]:
    """Generate probabilistic forecasts for a univariate time series.

    Parameters
    ----------
    y_raw : array-like, shape (n,)
        Historical observations.  NaNs are interpolated.
    horizon : int
        Number of steps to forecast.
    freq : str
        Frequency string ('H', 'D', 'W', 'M', '5T', etc.).
    n_samples : int
        Number of sample paths for probabilistic forecast.
    seed : int or None
        Random seed for reproducibility. If None, uses OS entropy.
    X_hist : array-like, shape (n, k) or (n,), optional
        Historical exogenous variables aligned with y_raw.  Aggregated to
        the Level (per-period) timescale via period mean and z-scored
        using training statistics.  Enters the Level Ridge by its change
        from the period before and its previous value.  Must be provided
        together with X_future.
    X_future : array-like, shape (horizon, k) or (horizon,), optional
        Future exogenous variables for the forecast horizon.  Same
        treatment as X_hist.  Must be provided together with X_hist.

    Returns
    -------
    samples : ndarray, shape (n_samples, horizon)
        Probabilistic forecast sample paths.

    Raises
    ------
    TypeError
        If freq is not a string, or horizon/n_samples are not integers.
    ValueError
        If horizon < 1, n_samples < 1, y is empty, not 1-dimensional or
        contains infinite values.
        If only one of X_hist/X_future is provided, or shapes are inconsistent.

    Notes
    -----
    The changes and previous values of the exog columns are appended
    directly to the Level Ridge feature matrix, the error-correction form
    of a regression on them.  No separate gating step is used: FLAIR's existing
    LOOCV soft-averaged Ridge already shrinks columns whose contribution
    to LOO error is negligible, so noise exog is naturally damped toward
    zero by the regularization that already runs in `_ridge_sa`.  This
    keeps the "One Ridge" property — exog support adds zero
    extra Ridge fits, no model selection, no auxiliary state.

    The exog signal is aggregated to the per-period (Level) timescale by
    taking the mean of each P-block.  Intra-period variation in X is not
    captured by this design.
    """
    return forecast_many(
        [y_raw],
        horizon,
        freq,
        n_samples,
        seeds=[seed],
        X_hist=None if X_hist is None else [X_hist],
        X_future=None if X_future is None else [X_future],
    )[0]


# ── Class API ───────────────────────────────────────────────────────────


class FLAIR:
    """Factored Level And Interleaved Ridge forecaster.

    Parameters
    ----------
    freq : str
        Frequency string ('H', 'D', 'W', 'M', '5T', etc.).
    n_samples : int
        Default number of sample paths for probabilistic forecast.

    Example
    -------
    >>> model = FLAIR(freq='H')
    >>> samples = model.predict(y, horizon=24)
    >>> point = samples.mean(axis=0)
    """

    def __init__(
        self,
        freq: str,
        n_samples: int = 200,
        seed: int | None = None,
    ) -> None:
        if not isinstance(freq, str):
            raise TypeError(f"freq must be a string, got {type(freq).__name__}")
        if not isinstance(n_samples, (int, np.integer)):
            raise TypeError(f"n_samples must be an integer, got {type(n_samples).__name__}")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        self.freq = freq
        self.n_samples = n_samples
        self.seed = seed

    def predict(
        self,
        y: ArrayLike,
        horizon: int,
        n_samples: int | None = None,
        seed: int | None = None,
        X_hist: ArrayLike | None = None,
        X_future: ArrayLike | None = None,
    ) -> NDArray[np.floating]:
        """Generate probabilistic forecasts.

        Parameters
        ----------
        y : array-like, shape (n,)
            Historical observations.
        horizon : int
            Number of steps to forecast.
        n_samples : int, optional
            Override the default number of sample paths.
        seed : int or None, optional
            Override the default random seed.
        X_hist : array-like, shape (n, k) or (n,), optional
            Historical exogenous variables aligned with y.  See
            `forecast()` for details.
        X_future : array-like, shape (horizon, k) or (horizon,), optional
            Future exogenous variables for the forecast horizon.

        Returns
        -------
        samples : ndarray, shape (n_samples, horizon)
            Probabilistic forecast sample paths.
        """
        return forecast(
            y,
            horizon,
            self.freq,
            n_samples if n_samples is not None else self.n_samples,
            seed if seed is not None else self.seed,
            X_hist=X_hist,
            X_future=X_future,
        )
