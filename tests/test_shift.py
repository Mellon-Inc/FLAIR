"""The location shift is chosen where Level x Shape fits best, in data units."""

import numpy as np

from flaircast._forecast import _rank1_shift


def _shift(y: np.ndarray, P: int) -> float:
    """The location shift of one series folded by ``P``."""
    nc = len(y) // P
    k, _ = _rank1_shift(y[None, len(y) - nc * P :], np.array([np.std(y)]), np.array([y.min()]), P)
    return float(k[0])


def _daily(n_days: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(24 * n_days)
    return t, rng.standard_normal(len(t))


def test_multiplicative_series_keeps_small_shift() -> None:
    t, e = _daily(60, 0)
    level = np.linspace(200, 20, len(t))
    y = level * (1 + 0.5 * np.sin(2 * np.pi * t / 24)) * (1 + 0.01 * e)
    k = _shift(y, 24)
    assert k == 0.0


def test_additive_series_gets_large_shift() -> None:
    t, e = _daily(60, 1)
    y = np.linspace(200, 20, len(t)) + 30 * np.sin(2 * np.pi * t / 24) + e
    k = _shift(y, 24)
    assert k >= 3 * np.std(y) - y.min()


def test_shift_scales_with_the_data() -> None:
    t, e = _daily(40, 2)
    y = 5 + 3 * np.sin(2 * np.pi * t / 24) + 0.5 * e
    k = _shift(y, 24)
    for a in (1e-3, 1e3):
        ka = _shift(a * y, 24)
        assert np.isclose(ka, a * k, rtol=1e-9)


def test_shift_follows_the_final_period(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # Three days of hourly data: P=24 is selected, then the Ridge DoF guard
    # drops it to P=1, so the shift must be chosen for P=1.
    import flaircast._forecast as fc

    seen: list[int] = []
    real = fc._rank1_shift

    def spy(tail, scale, y_min, P):  # type: ignore[no-untyped-def]
        seen.append(P)
        return real(tail, scale, y_min, P)

    monkeypatch.setattr(fc, "_rank1_shift", spy)
    t, e = _daily(3, 4)
    y = 50 + 30 * np.sin(2 * np.pi * t / 24) + e
    s = fc.forecast(y, 24, "H", n_samples=50, seed=0)
    assert seen == [1]
    assert np.isfinite(s).all()


def test_large_negative_offset_matches_svd_choice() -> None:
    # Entries near 1e8 square to 1e16 in the Gram matrix, which swamps a
    # residual of order 1e3; the shift must still match the SVD-based choice.
    from scipy.linalg import svdvals

    t, e = _daily(60, 0)
    y = -1e8 + 30 * np.sin(2 * np.pi * t / 24) + e
    k = _shift(y, 24)
    base = y.reshape(60, 24).T
    scale, y_min = float(np.std(y)), float(np.min(y))
    from flaircast._constants import _SHIFT_GRID

    cands = sorted({max(c * scale - y_min, 0.0) for c in _SHIFT_GRID})
    rss = [float(np.sum(svdvals(base + kk)[1:] ** 2)) for kk in cands]
    assert k == cands[int(np.argmin(rss))]
