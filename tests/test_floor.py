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
