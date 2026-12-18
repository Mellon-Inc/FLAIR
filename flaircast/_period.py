"""MDL period selection.

`_select_period` chooses the primary period `P` for a series by
evaluating each candidate from the calendar table (`FREQ_TO_PERIODS`)
and picking the one whose period-folded matrix has the smallest residual
energy outside the leading singular triple, penalized by BIC.

Every candidate list implicitly includes ``P = 1`` (no periodicity).
The ``P = 1`` null model has ``RSS = Var(y) · T`` (total variance
around the mean) and ``k = 1`` parameter, while ``P ≥ 2`` has
``RSS = Σᵢ₌₂ σᵢ²`` (rank-1 residual) and ``k = P + n_c − 1``.
This unified BIC lets the MDL criterion reject periodicity when the
rank-1 fit improvement does not justify the extra Shape parameters.

Spectral candidates: the calendar table only knows periods that a clock
or a calendar imposes.  Machine cycles, shift rotations and sensor duty
cycles do not appear there, so the leading peaks of the periodogram are
added to the candidate set.  They are only *candidates*: the same BIC
decides between them, the calendar periods and the ``P = 1`` null, so a
spurious spectral peak costs one extra SVD and nothing else.

Returns the chosen `P`, the list of plausible secondary periods, the
canonical primary period for the frequency string, and the raw calendar
candidate list (for use by `_compute_cross_periods`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import svdvals

from ._constants import (
    _EPS_LOG,
    _MAX_COMPLETE,
    _MIN_COMPLETE,
    _N_SPECTRAL_CANDIDATES,
    _SPECTRAL_ALPHA,
)
from ._frequency import _get_period, _get_periods


def _spectral_candidates(y: NDArray[np.floating], k: int = _N_SPECTRAL_CANDIDATES) -> list[int]:
    """Integer periods of the ``k`` strongest periodogram peaks.

    The series is linearly detrended first so that a trend does not leak
    into the lowest frequencies.  Only local maxima of the periodogram
    count as peaks (a broad peak contributes one candidate, not several
    neighbouring bins), and only periods that leave at least
    ``_MIN_COMPLETE`` complete cycles are returned.
    """
    n = len(y)
    if k <= 0 or n < 2 * _MIN_COMPLETE:
        return []
    t = np.arange(n, dtype=float)
    x = y - np.polyval(np.polyfit(t, y, 1), t)
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n)
    if len(power) < 3:
        return []
    inner = np.arange(1, len(power) - 1)
    # Many series are red (trends, random-walk levels), so a white-noise
    # reference lets low-frequency wander pass as peaks.  Divide the
    # periodogram by the AR(1) spectrum fitted at lag 1 (Gilman et al.,
    # 1963) so that the test below asks whether a peak stands out from a
    # red background rather than from a flat one.
    r = float(np.dot(x[1:], x[:-1]) / max(float(np.dot(x, x)), _EPS_LOG))
    r = min(max(r, 0.0), 0.99)
    power = power * (1.0 - 2.0 * r * np.cos(2.0 * np.pi * freqs) + r * r) / (1.0 - r * r)
    is_peak = (power[inner] > power[inner - 1]) & (power[inner] >= power[inner + 1])
    # Relative to that reference the periodogram ordinates are roughly
    # i.i.d. exponential, so a peak is kept only if it exceeds the level
    # that any of the ``M`` ordinates would reach with probability 5 %
    # (Bonferroni).  The noise mean is estimated as median / ln 2, which a
    # few strong peaks do not inflate.
    m_ord = len(inner)
    noise_mean = float(np.median(power[inner])) / np.log(2.0)
    threshold = noise_mean * np.log(m_ord / _SPECTRAL_ALPHA)
    is_peak &= power[inner] > threshold
    peaks = inner[is_peak]
    out: list[int] = []
    for i in peaks[np.argsort(power[peaks])[::-1]]:
        p = round(float(1.0 / freqs[i]))
        if p >= 2 and n // p >= _MIN_COMPLETE and p not in out:
            out.append(p)
        if len(out) >= k:
            break
    return out


def _select_period(
    y: NDArray[np.floating],
    n: int,
    freq: str,
) -> tuple[int, list[int], int, list[int], NDArray[np.floating], int]:
    """MDL period selection via BIC on the SVD spectrum.

    For each candidate period ``P ≥ 2`` the series is reshaped into a
    ``(P × n_c)`` matrix and the rank-1 residual energy is computed.
    The ``P = 1`` null model (mean + noise) is always evaluated as a
    baseline so that BIC can reject periodicity entirely.

    BIC per observation for ``P ≥ 2`` (``T = n_c · P``):
        ``log(RSS₁ / T) + (P + n_c − 1) · log(T) / T``
    BIC per observation for ``P = 1``:
        ``log(Var(y_sel)) + log(T) / T``

    Returns ``(P, secondary, period, cal, svd_s, nc_svd)``.
    """
    period = _get_period(freq)
    cal = _get_periods(freq)
    calendar = [p for p in cal if p >= 2 and n // p >= _MIN_COMPLETE] if cal else []
    # A spectral period that divides or is a multiple of a calendar period
    # describes the same cycle (a harmonic, or several cycles folded
    # together), which the calendar candidate and Shape₂ already cover.
    spectral = [
        p for p in _spectral_candidates(y) if not any(p % c == 0 or c % p == 0 for c in calendar)
    ]
    candidates = sorted(set(calendar) | set(spectral))
    if not candidates:
        if max(period, 1) >= 2 and n // max(period, 1) >= _MIN_COMPLETE:
            candidates = [max(period, 1)]
        else:
            return 1, [], period, cal, np.zeros(1), 0

    # Window length keyed to the calendar candidates when there are any, so
    # adding spectral candidates never changes how calendar periods are scored.
    T_max = min(n, _MAX_COMPLETE * min(calendar or candidates))
    y_sel = y[-T_max:]
    # Candidates are scored on different sample sizes ``T = n_c · P``, so
    # their BIC is compared per observation (``BIC / T``, the description
    # length per sample), so a candidate is not scored on how many rows it
    # happens to cover.  Per observation, a change of units shifts every
    # candidate by the same ``log a²``, so the choice is scale-invariant
    # even without the standardisation below; the window is still
    # standardised so that the ``_EPS_LOG`` floor on ``RSS / T`` is unit-free.
    # A constant series has a std of rounding noise, not 0; dividing by it
    # would blow that noise up to unit variance and let it look periodic.
    sd = float(np.std(y_sel))
    if sd > 1e-12 * float(np.max(np.abs(y_sel))):
        y_sel = y_sel / sd

    # P=1 null: mean + noise, 1 parameter.
    rss_null = float(np.var(y_sel) * T_max)
    bic_null = np.log(max(rss_null / T_max, _EPS_LOG)) + np.log(T_max) / T_max

    best_P, best_bic = 1, bic_null
    best_svd_s = np.zeros(1)
    nc_svd = 0
    for p_cand in candidates:
        nc = T_max // p_cand
        if nc < _MIN_COMPLETE:
            continue
        mat_c = y_sel[-(nc * p_cand) :].reshape(nc, p_cand).T
        s = svdvals(mat_c)
        rss1 = float(np.sum(s[1:] ** 2))
        T = nc * p_cand
        bic = np.log(max(rss1 / T, _EPS_LOG)) + (p_cand + nc - 1) * np.log(T) / T
        if bic < best_bic:
            best_P, best_bic = p_cand, bic
            best_svd_s = s
            nc_svd = nc
    P = best_P

    if P in calendar or not cal:
        secondary = [p for p in cal if p != P and p > P] if cal else []
    else:
        # A spectral (non-calendar) primary period: keep only calendar
        # periods it divides, so cross-period lags stay whole cycles.
        secondary = [p for p in cal if p > P and p % P == 0]
    return P, secondary, period, cal, best_svd_s, nc_svd
