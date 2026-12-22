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
"""

from __future__ import annotations

import numpy as np

from ._constants import _EPS_LOG, _GRAM_MIN_REL, _MAX_COMPLETE, _MIN_COMPLETE
from ._stack import Float, Index, _rank1_residual


def _period_candidates(n: int, period: int, cal: list[int]) -> list[int]:
    """Periods a series of length ``n`` can be folded by.

    The calendar periods with at least ``_MIN_COMPLETE`` complete cycles;
    without any, the canonical period of the frequency if it has that many.
    """
    candidates = [p for p in cal if p >= 2 and n // p >= _MIN_COMPLETE]
    if not candidates and period >= 2 and n // period >= _MIN_COMPLETE:
        candidates = [period]
    return candidates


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

    ``Y`` holds one series per row.  Returns the period of each row.
    """
    B, n = Y.shape
    best_P = np.ones(B, dtype=np.intp)
    if not candidates:
        return best_P

    T_max = min(n, _MAX_COMPLETE * min(candidates))
    Ysel = Y[:, -T_max:]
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
        nc = T_max // p
        if nc < _MIN_COMPLETE:
            continue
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
        bic = np.log(np.maximum(rss1 / T, _EPS_LOG)) + (p + nc - 1) * np.log(T) / T
        better = bic < best_bic
        best_P[better] = p
        best_bic = np.where(better, bic, best_bic)
    return best_P
