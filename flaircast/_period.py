"""MDL period selection.

`_select_period` chooses the primary period `P` for a series by
evaluating each candidate from the calendar (`_frequency._get_periods`)
and picking the one whose period-folded matrix has the smallest residual
energy outside the leading singular triple, penalized by BIC.

Every candidate list implicitly includes ``P = 1`` (no periodicity).
The ``P = 1`` null model has ``RSS = Var(y) · T`` (total variance
around the mean) and ``k = 1`` parameter, while ``P ≥ 2`` has
``RSS = Σᵢ₌₂ σᵢ²`` (rank-1 residual) and ``k = P + n_c − 1``.
This unified BIC lets the MDL criterion reject periodicity when the
rank-1 fit improvement does not justify the extra Shape parameters.

The calendar only knows the cycles a clock or a calendar imposes.
`_spectral_period` therefore nominates one more period per series, the
strongest peak of the periodogram, for cycles such as those of a machine.
A calendar period is given by the frequency, but this one was searched for
in the data, so it is accepted only if its Shape alone pays for itself,
including the cost of naming one of the ``M`` searched frequencies.

One period is folded, and the Level carries the calendar periods it divides.
A cycle that is neither (60 hours next to a day) fits nowhere, so `_foreign_cycles` runs the
same search and the same test on what the fold leaves and takes such cycles
out of the series.
"""

from __future__ import annotations

import numpy as np

from ._constants import _EPS_LOG, _GRAM_MIN_REL, _MAX_COMPLETE, _MIN_COMPLETE
from ._stack import Float, Index, _mv, _rank1_residual


def _period_candidates(n: int, period: int, cal: list[int]) -> list[int]:
    """Periods a series of length ``n`` can be folded by.

    The calendar periods with at least ``_MIN_COMPLETE`` complete cycles;
    without any, the canonical period of the frequency if it has that many.
    """
    candidates = [p for p in cal if p >= 2 and n // p >= _MIN_COMPLETE]
    if not candidates and period >= 2 and n // period >= _MIN_COMPLETE:
        candidates = [period]
    return candidates


def _detrend(Y: Float) -> Float:
    """Rows minus their least-squares line."""
    t = np.arange(Y.shape[1]) - (Y.shape[1] - 1) / 2
    X = Y - np.mean(Y, axis=1, keepdims=True)
    return X - (np.sum(X * t, axis=1) / np.sum(t * t))[:, None] * t  # type: ignore[no-any-return]


def _spectral_period(Y: Float, calendar: list[int]) -> tuple[Index, int]:
    """Period of the strongest periodogram peak of each row (0 = none).

    The rows are detrended, and the periodogram is divided by the spectrum
    of an AR(1) fitted at lag 1, so that a peak has to stand out from the
    red background most series have.  Against that background an ordinate
    is exponential with mean ``σ²`` (estimated as median / ln 2, which a few
    peaks do not inflate), and a sinusoid there raises the log-likelihood by
    ``power / σ²``.  The sinusoid costs ``log n`` for its amplitude and phase
    and ``log M`` for naming one of the ``M`` frequencies, so a peak counts
    only above ``σ² (log n + log M)``.

    The bins are whole numbers of cycles per window, and ``n / k`` is seldom
    the period of a long cycle.  The position of a sinusoid between the bins
    follows from the complex ordinates at the peak and its two neighbours
    (Jacobsen & Kootsookos, 2007); the period is ``n`` over that position,
    rounded to a whole number of steps.

    A period that divides, or is a multiple of, a calendar candidate is
    treated as the same cycle and dropped, and so is a peak within half a bin
    of it.  For a steady cycle the position has a standard error of about
    ``0.5 / sqrt(log n + log M)`` bins at the threshold (0.14 for n = 1000), so
    a peak of the calendar cycle itself almost always stays inside that.
    Returns the periods and ``M``.
    """
    B, n = Y.shape
    p = np.zeros(B, dtype=np.intp)
    M = (n - 1) // 2 - 1 if n % 2 else n // 2 - 1
    if n < 2 * _MIN_COMPLETE:
        return p, M
    X = _detrend(Y)
    energy = np.sum(X * X, axis=1)
    # A constant or exactly linear series leaves only rounding noise.
    live = energy > n * (1e-12 * np.max(np.abs(Y), axis=1)) ** 2
    r = np.sum(X[:, 1:] * X[:, :-1], axis=1) / np.where(live, energy, 1.0)
    freqs = np.fft.rfftfreq(n)
    F = np.fft.rfft(X, axis=1)
    power = np.abs(F) ** 2
    power *= 1.0 - 2.0 * r[:, None] * np.cos(2.0 * np.pi * freqs) + (r * r)[:, None]

    inner = power[:, 1:-1]
    periods = np.rint(1.0 / freqs[1:-1]).astype(np.intp)
    level = np.median(inner, axis=1) / np.log(2.0) * (np.log(n) + np.log(M))
    peak = (inner > power[:, :-2]) & (inner >= power[:, 2:]) & (inner > level[:, None])
    peak &= live[:, None] & (periods >= 2) & (n // periods >= _MIN_COMPLETE)
    top = np.argmax(np.where(peak, inner, -1.0), axis=1)

    rows = np.flatnonzero(peak[np.arange(B), top])
    k = top[rows] + 1  # bin 0 is not in ``inner``
    left, mid, right = F[rows, k - 1], F[rows, k], F[rows, k + 1]
    shift = np.real((left - right) / (2.0 * mid - left - right))
    cycles = k + np.clip(shift, -1.0, 1.0)
    # A cycle that fits the window exactly ``_MIN_COMPLETE`` times can read as
    # slightly longer, so the period is capped, not dropped.
    found = np.minimum(np.rint(n / cycles).astype(np.intp), n // _MIN_COMPLETE)
    keep = np.ones(len(rows), dtype=bool)
    for c in calendar:
        keep &= (found % c != 0) & (c % found != 0) & (np.abs(cycles - n / c) >= 0.5)
    p[rows[keep]] = found[keep]
    return p, M


def _fold_bic(Ysel: Float, p: int) -> Float:
    """BIC per observation of the rank-1 fit of each row folded by ``p``.

    ``log(RSS₁ / T) + (P + n_c − 1) · log(T) / T`` with ``T = n_c · P``.
    """
    B, T_max = Ysel.shape
    nc = T_max // p
    # The rank-1 residual is ``‖A‖_F² − σ₁²``; both terms follow from the
    # Gram matrix of the folded ``A`` on its smaller side.
    A = Ysel[:, -(nc * p) :].reshape(B, nc, p)
    At = A.transpose(0, 2, 1)
    gram = np.matmul(At, A) if nc >= p else np.matmul(A, At)
    rss1 = _rank1_residual(gram)
    # The Gram matrix squares the data, so a residual below about
    # ``sqrt(eps)`` of the total energy is rounding noise there (e.g. a
    # large offset with a small seasonal signal).  Take it from the SVD.
    low = np.flatnonzero(rss1 < _GRAM_MIN_REL * np.trace(gram, axis1=1, axis2=2))
    if len(low):
        s = np.linalg.svd(At[low], compute_uv=False)
        rss1[low] = np.sum(s[:, 1:] ** 2, axis=1)
    T = nc * p
    return np.log(np.maximum(rss1 / T, _EPS_LOG)) + (p + nc - 1) * np.log(T) / T  # type: ignore[no-any-return]


def _shape_gain(X: Float, p: int) -> Float:
    """What a Shape of ``p`` phases is worth per observation, net of its cost.

    Compares one mean per cycle with the same plus one mean per phase:
    ``log(RSS_flat / RSS_phase) − (P − 1) · log(T) / T``.  The BIC of the
    rank-1 fit cannot tell this, because the Level of a short cycle follows a
    wandering series closely whether or not anything repeats.  ``X`` holds
    detrended rows, since a trend has the same slope in every cycle.
    """
    B, T_max = X.shape
    nc = T_max // p
    A = X[:, -(nc * p) :].reshape(B, nc, p)
    A = A - np.mean(A, axis=2, keepdims=True)
    rss_flat = np.sum(A * A, axis=(1, 2))
    rss_phase = rss_flat - nc * np.sum(np.mean(A, axis=1) ** 2, axis=1)
    T = nc * p
    ratio = np.maximum(rss_flat, _EPS_LOG) / np.maximum(rss_phase, _EPS_LOG)
    return np.log(ratio) - (p - 1) * np.log(T) / T  # type: ignore[no-any-return]


def _select_period(Y: Float, candidates: list[int]) -> Index:
    """MDL period selection via BIC on the SVD spectrum, for series of equal length.

    For each candidate period ``P ≥ 2`` the series is reshaped into a
    ``(P × n_c)`` matrix and the rank-1 residual energy is computed.
    The ``P = 1`` null model (mean + noise) is always evaluated as a
    baseline so that BIC can reject periodicity entirely.

    BIC per observation for ``P ≥ 2`` (``T = n_c · P``):
        ``log(RSS₁ / T) + (P + n_c − 1) · log(T) / T``
    BIC per observation for ``P = 1``:
        ``log(Var(y_sel)) + log(T) / T``

    The period found by ``_spectral_period`` competes on the same scale with
    ``2 · log(M) / T`` added for the search, and its Shape alone must be worth
    that cost too (see ``_shape_gain``).

    ``Y`` holds one series per row.  Returns the period of each row.
    """
    B, n = Y.shape
    best_P = np.ones(B, dtype=np.intp)
    # Keyed to the calendar, so the search never changes how it is scored.
    # The search sees the same window as the scores.
    T_max = min(n, _MAX_COMPLETE * min(candidates)) if candidates else n
    Ysel = Y[:, -T_max:]
    found, M = _spectral_period(Ysel, candidates)
    if not candidates and not found.any():
        return best_P

    # Candidates are scored on different sample sizes ``T = n_c · P``, so
    # their BIC is compared per observation (``BIC / T``, the description
    # length per sample), so a candidate is not scored on how many rows it
    # happens to cover.  Per observation, a change of units shifts every
    # candidate by the same ``log a²``, so the choice is scale-invariant
    # even without the standardisation below; the window is still
    # standardised so that the ``_EPS_LOG`` floor on ``RSS / T`` is unit-free.
    # A constant series has a std of rounding noise, not 0; dividing by it
    # would blow that noise up to unit variance and let it look periodic.
    sd = np.std(Ysel, axis=1)
    scaled = sd > 1e-12 * np.max(np.abs(Ysel), axis=1)
    Ysel = Ysel / (sd if scaled.all() else np.where(scaled, sd, 1.0))[:, None]

    # P=1 null: mean + noise, 1 parameter.
    rss_null = np.var(Ysel, axis=1) * T_max
    best_bic = np.log(np.maximum(rss_null / T_max, _EPS_LOG)) + np.log(T_max) / T_max
    for p in candidates:
        if T_max // p < _MIN_COMPLETE:
            continue
        bic = _fold_bic(Ysel, p)
        better = bic < best_bic
        best_P[better] = p
        best_bic = np.where(better, bic, best_bic)
    for p in np.unique(found[found > 0]).tolist():
        if T_max // p < _MIN_COMPLETE:
            continue
        rows = np.flatnonzero(found == p)
        search = 2.0 * np.log(M) / (T_max // p * p)
        better = _fold_bic(Ysel[rows], p) + search < best_bic[rows]
        better &= _shape_gain(_detrend(Ysel[rows]), p) > search
        best_P[rows[better]] = p
    return best_P


def _cycle(X: Float, p: int, t: Index) -> Float:
    """Mean of each phase of ``p`` over the complete cycles at the end of ``X``.

    Evaluated at the times ``t``, counted from the end of ``X`` (the first
    step ahead is 0, the last observation -1).
    """
    B, n = X.shape
    nc = n // p
    return np.mean(X[:, n - nc * p :].reshape(B, nc, p), axis=1)[:, t % p]  # type: ignore[no-any-return]


def _swell(X: Float, c: Float) -> Float:
    """Least-squares fit of the cycle ``c`` with an amplitude linear in time, ``(a + b t) c``."""
    t = np.linspace(-1.0, 1.0, X.shape[1])
    G = np.stack([c, t * c], axis=2)
    gram = np.matmul(G.transpose(0, 2, 1), G)
    coef = np.matmul(
        np.linalg.pinv(gram, hermitian=True), _mv(G.transpose(0, 2, 1), X)[:, :, None]
    )
    return np.matmul(G, coef)[:, :, 0]  # type: ignore[no-any-return]


def _foreign_cycles(Y: Float, P: Index, calendar: list[int], horizon: int) -> tuple[Float, Float]:
    """Cycles that fit neither the period of a row nor the calendar.

    The phase means of ``P``, and those of the calendar periods it divides if
    they are worth their cost, are taken out of the detrended row, with an
    amplitude that may grow or shrink in time (`_swell`).  Otherwise a season
    that grows would leave two peaks next to its own.  If the periodogram of
    what is left has a peak (`_spectral_period`) and the Shape of that period
    is worth its cost and the search (`_shape_gain`), its phase means are a
    cycle of their own.  They are taken out too, and the search repeats until
    nothing is accepted.  Divisors and multiples of ``P`` and of the calendar
    periods are not searched for.

    Returns the sum of these cycles over the history ``(series, n)`` and over
    the horizon ``(series, horizon)``; both are zero for most series.
    """
    B, n = Y.shape
    past, future = np.zeros((B, n)), np.zeros((B, horizon))
    T = min(n, _MAX_COMPLETE * min(calendar)) if calendar else n
    if T < 2 * _MIN_COMPLETE:
        return past, future
    t = np.arange(-n, horizon)
    window = t[n - T : n]
    size = np.max(np.abs(Y), axis=1)
    for base in np.unique(P).tolist():
        rows = np.flatnonzero(base == P)
        X = _detrend(Y[rows, n - T :])
        known = sorted({base, *calendar} - {1}) if base == 1 or base in calendar else [base]
        for p in known if base > 1 else []:
            if p % base == 0 and T // p >= _MIN_COMPLETE:
                # A longer season has to be worth its cost: averaged over a few
                # turns it would take a share of every other cycle with it.
                keep = (p == base) | (_shape_gain(X, p) > 0.0)
                c = _cycle(X, p, window)
                X = X - keep[:, None] * _swell(X, c)
        while len(rows):
            found, M = _spectral_period(X, known)
            # What is left of an exactly periodic series is rounding noise.
            found[np.std(X, axis=1) <= 1e-9 * size[rows]] = 0
            hit = np.zeros(len(rows), dtype=bool)
            for p in np.unique(found[found > 0]).tolist():
                r = np.flatnonzero(found == p)
                r = r[_shape_gain(X[r], p) > 2.0 * np.log(M) / (T // p * p)]
                c = _cycle(X[r], p, t)
                c -= np.mean(c[:, n - T // p * p : n], axis=1, keepdims=True)
                past[rows[r]] += c[:, :n]
                future[rows[r]] += c[:, n:]
                X[r] -= c[:, n - T : n]
                hit[r] = True
            rows, X = rows[hit], X[hit]
    return past, future
