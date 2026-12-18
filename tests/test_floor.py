"""The lower clip must not pin a declining series at its past minimum."""

import numpy as np

from flaircast import forecast


def test_downtrend_can_go_below_past_minimum() -> None:
    rng = np.random.default_rng(1)
    n = 24 * 60
    t = np.arange(n)
    y = np.linspace(200, 40, n) * (1 + 0.5 * np.sin(2 * np.pi * t / 24))
    y = y * (1 + 0.03 * rng.standard_normal(n))
    s = forecast(y, 24 * 14, "H", n_samples=100, seed=0)
    assert np.median(s, axis=0).min() < y.min()
    assert s.min() >= 0.0


def test_negative_series_samples_can_go_below_past_minimum() -> None:
    rng = np.random.default_rng(2)
    n = 24 * 40
    t = np.arange(n)
    y = -50 + 10 * np.sin(2 * np.pi * t / 24) - np.linspace(0, 40, n) + rng.standard_normal(n)
    s = forecast(y, 24 * 7, "H", n_samples=100, seed=0)
    assert np.isfinite(s).all()
    assert s.min() < y.min()


def test_mixed_sign_floor_not_above_global_minimum() -> None:
    # Old negative values, recent window positive and narrow: the floor
    # must not move above anything the series has already shown.
    rng = np.random.default_rng(3)
    n = 24 * 60
    t = np.arange(n)
    y = (
        5
        + 8 * np.sin(2 * np.pi * t / 24) * np.linspace(1, 0.15, n)
        + np.linspace(-3, 10, n)
        + 0.3 * rng.standard_normal(n)
    )
    s = forecast(y, 24, "H", n_samples=200, seed=0)
    lookback = 50
    rec = y[-lookback:]
    tight_floor = 2 * rec.min() - rec.max()
    assert y.min() < 0 < tight_floor
    assert s.min() < tight_floor
