"""Shape estimation primitives.

Hosts the two Shape stages of the FLAIR pipeline:

- `_estimate_shape` — Shape₁ as a single frozen vector, the average of
  within-period proportions from the last ``K*`` periods (`_k_star`).  An
  earlier version conditioned on a secondary period context via
  Dirichlet-Multinomial smoothing; the 97-configuration ablation
  showed this refinement is marginally harmful (−0.4 % relMASE,
  −0.9 % relCRPS) because the Prior-centered Ridge already captures
  weekly structure via cross-period lags, so FLAIR uses one global
  Shape with no context conditioning.

- `_compute_shape2` — Shape₂ (BIC-gated empirical Bayes shrinkage of a
  secondary periodic Level pattern, e.g. annual seasonality of a daily
  series).  Selects between a first-harmonic prior (2 params) and the
  flat prior (0 params) by the same MDL principle FLAIR uses for
  primary period selection.

- `_compute_cross_periods` — derives Ridge cross-period lag indices
  from the secondary period list returned by `_period._select_period`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._constants import (
    _EPS,
    _EPS_LOG,
    _EPS_SHAPE,
    _PHASE_NOISE_K,
    _SHAPE_DRIFT_MAX_LAG,
    _SHAPE_K,
)


def _compute_shape2(
    L: NDArray[np.floating],
    cp: int,
    n_complete: int,
) -> NDArray[np.floating] | None:
    """Shape₂ with MDL-gated empirical Bayes shrinkage.

    Shape₂ = w × raw_proportions + (1−w) × prior
    w = nc₂ / (nc₂ + cp)

    The prior is selected by BIC (MDL): first harmonic (2 params) vs
    flat (0 params).  When the harmonic is not justified by data, the
    flat prior `S₂ = 1` keeps deseasonalization negligible — same MDL
    principle as BIC period selection.
    """
    nc2 = n_complete // cp
    if nc2 < 2:
        return None

    pos = np.arange(n_complete) % cp
    S2_raw = np.zeros(cp)
    for d in range(cp):
        vals = L[pos == d]
        S2_raw[d] = vals.mean() if len(vals) > 0 else 1.0
    raw_mean = S2_raw.mean()
    if raw_mean < _EPS:
        return None
    S2_raw = S2_raw / raw_mean

    # First harmonic fit
    t = np.arange(cp, dtype=float)
    cos_b = np.cos(2 * np.pi * t / cp)
    sin_b = np.sin(2 * np.pi * t / cp)
    S2_c = S2_raw - 1.0
    a = 2.0 * np.mean(S2_c * cos_b)
    b = 2.0 * np.mean(S2_c * sin_b)
    S2_harmonic = 1.0 + a * cos_b + b * sin_b

    # MDL gate: BIC selects harmonic (2 params) vs flat (0 params)
    RSS_flat: float = float(np.sum(S2_c**2))
    RSS_harmonic: float = float(np.sum((S2_raw - S2_harmonic) ** 2))
    bic_flat = cp * np.log(max(RSS_flat / cp, _EPS_LOG))
    bic_harmonic = cp * np.log(max(RSS_harmonic / cp, _EPS_LOG)) + 2 * np.log(cp)
    S2_prior = S2_harmonic if bic_harmonic < bic_flat else np.ones(cp)

    # Empirical Bayes weight
    w = nc2 / (nc2 + cp)
    S2 = w * S2_raw + (1 - w) * S2_prior

    S2 = np.maximum(S2, _EPS_SHAPE)
    S2 = S2 / S2.mean()
    return np.asarray(S2, dtype=np.float64)


def _shape_noise_drift(mat: NDArray[np.floating]) -> tuple[float, float]:
    """Per-cycle noise ``v_e`` and drift ``v_d`` of the within-period proportions.

    Each column of ``mat`` is normalised to proportions ``p_c``.  If
    ``p_c = s_c + e_c`` with i.i.d. noise of variance ``v_e`` and a Shape
    ``s_c`` that drifts as a random walk with step variance ``v_d``, then
    ``D_h = mean_c ‖p_c − p_{c−h}‖² = 2 v_e + h v_d``.  The two variances
    are the intercept / 2 and the slope of a least-squares line through
    ``(h, D_h)`` for ``h = 1 .. min(10, n − 1)``, each clipped at 0.
    """
    totals = mat.sum(axis=0)
    valid = totals > _EPS
    props = np.where(valid, mat / np.where(valid, totals, 1.0), 0.0)
    n = mat.shape[1]
    hs, ds = [], []
    for h in range(1, min(_SHAPE_DRIFT_MAX_LAG, n - 1) + 1):
        pair = valid[h:] & valid[:-h]
        if not pair.any():
            continue
        diff = props[:, h:][:, pair] - props[:, :-h][:, pair]
        hs.append(h)
        ds.append(float(np.mean(np.sum(diff**2, axis=0))))
    if len(hs) < 2:
        return 0.0, 0.0
    slope, intercept = np.polyfit(np.asarray(hs, float), np.asarray(ds), 1)
    return max(float(intercept) / 2.0, 0.0), max(float(slope), 0.0)


def _k_star(mat: NDArray[np.floating], n_complete: int) -> int:
    """Number of recent cycles to average for the frozen Shape.

    Averaging the last ``K`` cycles to predict the next one has expected
    squared error ``v_e / K + v_d (K + 1)(2K + 1) / (6K)``; setting the
    derivative in ``K`` to zero gives ``K* = sqrt(3 v_e / v_d + 1/2)``.
    Without drift every cycle helps.  ``K*`` is capped at
    ``_PHASE_NOISE_K``, so the Shape and the phase-noise residuals look at
    the same recent cycles; without the cap, series with no measurable
    drift averaged hundreds of cycles and lost recent Shape changes.
    Below three cycles the variances cannot be estimated and ``_SHAPE_K``
    is used.
    """
    if n_complete < 3:
        return min(_SHAPE_K, n_complete)
    k_max = min(_PHASE_NOISE_K, n_complete)
    v_e, v_d = _shape_noise_drift(mat)
    if v_d <= 0.0:
        return k_max
    k = round(float(np.sqrt(3.0 * v_e / v_d + 0.5)))
    return min(max(k, 1), k_max)


def _estimate_shape(
    mat: NDArray[np.floating],
    n_complete: int,
    P: int,
    secondary: list[int],  # retained for API stability
    L: NDArray[np.floating],  # retained for API stability
    horizon: int,
) -> tuple[NDArray[np.floating], NDArray[np.floating], int]:
    """Frozen Shape: global average of within-period proportions.

    The Shape is a single fixed vector ``S ∈ Δ^{P−1}`` broadcast across
    all forecast and historical steps.  Earlier versions conditioned on a
    secondary period (e.g. day-of-week for hourly data) via
    Dirichlet-Multinomial smoothing; the 97-configuration ablation
    showed this refinement is marginally harmful (−0.4 % relMASE,
    −0.9 % relCRPS) because the Prior-centered Ridge already captures
    weekly structure through cross-period lags.  Removing it gives a
    purer "frozen Shape" method that is simpler, slightly better, and
    consistent with the BBP sub-criticality of the rank-1 residual's
    second singular vector.

    The ``secondary`` and ``L`` parameters are retained for API
    stability — the rest of the pipeline still uses ``secondary`` for
    Ridge cross-period lags via ``_compute_cross_periods``.

    Returns
    -------
    S_forecast : ndarray, shape (m, P)
        Per-block forecast Shape, where ``m = ceil(horizon / P)``.
    S_hist : ndarray, shape (n_complete, P)
        Per-period historical Shape used for the rank-1 reconstruction
        residual that drives the phase-noise sampler.
    m : int
        Number of period blocks the forecast horizon spans.
    """
    K = _k_star(mat, n_complete)
    recent = mat[:, -K:]
    totals = recent.sum(axis=0, keepdims=True)
    S_global = np.where(totals > _EPS, recent / totals, 1.0 / P).mean(axis=1)
    S_global /= max(S_global.sum(), _EPS)

    m = int(np.ceil(horizon / P))
    S_forecast = np.tile(S_global, (m, 1))
    S_hist = np.tile(S_global, (n_complete, 1))
    return S_forecast, S_hist, m


def _compute_cross_periods(
    secondary: list[int],
    P: int,
    period: int,
    n_complete: int,
) -> tuple[list[int], int]:
    """Compute cross-period Ridge lag indices from the secondary period list.

    Returns `(cross_periods, max_cp)` where `max_cp` is the lag at which
    the Ridge will inject a per-period seasonal feature.
    """
    cross_periods: list[int] = []
    for sp in secondary:
        cp = sp // P if P >= 2 else sp
        if 2 <= cp <= n_complete // 2:
            cross_periods.append(cp)
    if P == 1 and period >= 2 and period <= n_complete // 2:
        cross_periods = sorted(set(cross_periods) | {period})
    max_cp = max(cross_periods) if cross_periods else 0
    return cross_periods, max_cp
