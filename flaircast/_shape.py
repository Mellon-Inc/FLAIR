"""Shape estimation primitives.

Hosts the two Shape stages of the FLAIR pipeline:

- `_estimate_shape` — Shape₁ as a single frozen vector, the average of
  within-period proportions from the last ``K`` periods (`_shape_window`).  An
  earlier version conditioned on a secondary period context via
  Dirichlet-Multinomial smoothing; the 97-configuration ablation
  showed this refinement is marginally harmful (−0.4 % relMASE,
  −0.9 % relCRPS) because the Prior-centered Ridge already captures
  weekly structure via cross-period lags, so FLAIR uses one Shape
  with no context conditioning.

- `_compute_shape2` — Shape₂ (BIC-gated empirical Bayes shrinkage of a
  secondary periodic Level pattern, e.g. annual seasonality of a daily
  series).  Selects between a first-harmonic prior (2 params) and the
  flat prior (0 params) by the same MDL principle FLAIR uses for
  primary period selection.

- `_compute_cross_periods` — derives Ridge cross-period lag indices
  from the secondary periods of the calendar.

The folded matrix of a stack is ``(series, cycle, phase)``.
"""

from __future__ import annotations

import numpy as np

from ._constants import (
    _EPS,
    _EPS_LOG,
    _EPS_SHAPE,
    _PHASE_NOISE_K,
    _SHAPE_K,
)
from ._stack import Float, Index, Mask, _dot


def _compute_shape2(L: Float, cp: int) -> tuple[Float, Mask]:
    """Shape₂: the season of the Level, trusted as far as its cycles agree.

    The last ``nc₂ = n_c // cp`` seasons are averaged, each as the deviation
    from its own mean Level.  With ``r̄`` the average and ``V`` the variance
    of a single season around it (summed over the phases), the average
    carries noise of size ``V / nc₂``, so it is shrunk to flat by

        ``w = max(0, 1 − (V / nc₂) / ‖r̄‖²)``,   ``S₂ = 1 + w · r̄``,

    the positive-part James–Stein weight with the noise read off the
    series.  Seasons that repeat are kept, seasons that do not are dropped,
    and no form is assumed across the phases.

    A Level that grows through a season would leave a sawtooth in ``r̄``
    that the Level Ridge then counts twice, so the slope between the
    neighbouring season means is taken out first.

    ``L`` is ``(series, cycle)`` with at least two seasons
    (``n_c // cp ≥ 2``).  Returns ``(S2, flat)``: Shape₂ as
    ``(series, cp)``, indexed by the position from the first cycle, and the
    series whose Level is too small to take proportions of, which get
    ``S₂ = 1``.
    """
    B, nc = L.shape
    nc2 = nc // cp
    rem = nc - nc2 * cp
    mean = L.mean(axis=1)
    flat = mean < _EPS
    seasons = L[:, rem:].reshape(B, nc2, cp) / np.where(flat, 1.0, mean)[:, None, None]
    level = seasons.mean(axis=2)
    slope = np.gradient(level, axis=1) / cp
    r = seasons - level[:, :, None] - slope[:, :, None] * (np.arange(cp) - (cp - 1) / 2)
    r_mean = r.mean(axis=1)
    noise = np.sum((r - r_mean[:, None]) ** 2, axis=(1, 2)) / ((nc2 - 1) * nc2)
    w = np.maximum(1.0 - noise / np.maximum(np.sum(r_mean**2, axis=1), _EPS_LOG), 0.0)
    S2 = np.maximum(1.0 + w[:, None] * r_mean, _EPS_SHAPE)
    S2 = np.roll(S2 / S2.mean(axis=1)[:, None], rem, axis=1)
    if flat.any():
        S2[flat] = 1.0
    return S2, flat


def _shape_variogram(p: Float, max_lag: int) -> Float:
    """Variogram ``D_h = mean_c ‖p_c − p_{c−h}‖²`` for ``h = 1 .. max_lag``.

    ``p`` holds the proportions as ``(series, phase, cycle)``, oldest cycle
    first.  Returns ``(series, max_lag)``.
    """
    B, P, nc = p.shape
    D = np.empty((B, max_lag))
    buf = np.empty(B * P * (nc - 1))
    for h in range(1, max_lag + 1):
        diff = buf[: B * P * (nc - h)].reshape(B, P, nc - h)
        np.subtract(p[:, :, h:], p[:, :, :-h], out=diff)
        # One inner product per series.  A sum over the whole stack (einsum)
        # would round differently for a stack of one and for a larger one.
        flat = diff.reshape(B, -1)
        D[:, h - 1] = _dot(flat, flat) / (nc - h)
    return D


def _window_from_variogram(D: Float) -> Index:
    """Smallest ``argmin_K B(K)`` for ``K = 1 .. D.shape[1]`` (see `_shape_window`)."""
    Ks = np.arange(1, D.shape[1] + 1, dtype=float)
    # Σ_{d<K} (K − d) D_d = K · Σ_{d<K} D_d − Σ_{d<K} d · D_d
    cs = np.cumsum(D, axis=1)
    zero = np.zeros((D.shape[0], 1))
    cD = np.concatenate([zero, cs[:, :-1]], axis=1)
    cdD = np.concatenate([zero, np.cumsum(Ks * D, axis=1)[:, :-1]], axis=1)
    B = cs / Ks - (Ks * cD - cdD) / Ks**2
    return np.argmin(B, axis=1) + 1  # type: ignore[no-any-return]


def _shape_window(p: Float) -> Index:
    """Number of recent cycles ``K`` to average for the frozen Shape.

    Write each cycle's proportions as ``p_c = s_c + e_c``: a Shape ``s_c``
    with stationary increments plus independent noise.  The mean of the
    last ``K`` cycles then misses the next observed cycle by

        ``B(K) = (1/K) Σ_{k=1..K} D_k − (1/K²) Σ_{d=1..K−1} (K − d) D_d``,

    which depends only on the observed variogram ``D`` (`_shape_variogram`),
    so neither the noise level nor a model of the drift has to be
    estimated.  ``K`` is the smallest minimiser of ``B``.  When the Shape
    drifts as a random walk (``D`` linear in ``h``) this is
    ``K* = sqrt(3 v_e / v_d + 1/2)``; when Shape changes do not persist
    (``D`` levels off) ``B`` keeps falling and long windows win.

    ``p`` holds the proportions of the usable cycles as
    ``(series, phase, cycle)``.  ``D_h`` averages pairs over the whole
    folded history, and lags (hence ``K``) go up to ``_PHASE_NOISE_K``
    cycles, the window the phase-noise residuals use.  With fewer than three
    usable cycles ``_SHAPE_K`` is kept.
    """
    B, _, nc = p.shape
    if nc < 3:
        return np.full(B, min(_SHAPE_K, nc), dtype=np.intp)
    return _window_from_variogram(_shape_variogram(p, min(nc - 1, _PHASE_NOISE_K)))


def _estimate_shape(M: Float, totals: Float) -> Float:
    """Frozen Shape: average of the within-period proportions of the last ``K`` cycles.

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

    ``M`` is the folded matrix ``(series, cycle, phase)`` and ``totals`` its
    cycle totals ``(series, cycle)``.  Cycles whose total is not positive
    are left out of the window choice and enter the average as a flat
    ``1 / P``.  Returns the Shape as ``(series, phase)``.
    """
    B, nc, P = M.shape
    usable = totals > _EPS
    whole = usable.all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.ascontiguousarray((M / totals[:, :, None]).transpose(0, 2, 1))
    K = np.minimum(_shape_window(p), nc)
    if not whole.all():
        p[~usable[:, None, :].repeat(P, axis=1)] = 1.0 / P
        for b in np.flatnonzero(~whole).tolist():
            ok = usable[b]
            if int(ok.sum()) < 3:
                K[b] = min(_SHAPE_K, nc)
                continue
            p_ok = np.ascontiguousarray((M[b, ok] / totals[b, ok, None]).T)
            K[b] = min(int(_shape_window(p_ok[None])[0]), nc)

    S = np.empty((B, P))
    for kv in np.unique(K).tolist():
        rows = np.flatnonzero(kv == K)
        S[rows] = p[rows][:, :, nc - kv :].mean(axis=2)
    S /= np.maximum(S.sum(axis=1), _EPS)[:, None]
    return S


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
