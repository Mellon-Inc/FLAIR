"""Tests for period selection, scale equivariance, the lower clip and short series."""

import numpy as np
import pytest

import flaircast._forecast as fc_mod
from flaircast import forecast
from flaircast._period import _select_period, _spectral_candidates


def _used_period(y, horizon, freq):
    """Return the P that forecast() actually folds the series with."""
    seen = {}
    orig = fc_mod._estimate_shape

    def spy(mat, n_complete, P, *args, **kwargs):
        seen["P"] = P
        return orig(mat, n_complete, P, *args, **kwargs)

    fc_mod._estimate_shape = spy
    try:
        forecast(y, horizon, freq, n_samples=20, seed=0)
    finally:
        fc_mod._estimate_shape = orig
    return seen.get("P")


class TestSpectralCandidates:
    @pytest.mark.parametrize("period,freq", [(17, "H"), (45, "10T")])
    def test_non_calendar_period_is_selected(self, period, freq):
        rng = np.random.default_rng(0)
        t = np.arange(period * 60)
        y = 100 + 30 * np.sin(2 * np.pi * t / period) + 3 * rng.standard_normal(len(t))
        assert period in _spectral_candidates(y)
        assert _select_period(y, len(y), freq)[0] == period

    def test_white_noise_gives_no_candidates(self):
        y = 100 + np.random.default_rng(1).standard_normal(2000)
        assert _spectral_candidates(y) == []

    def test_calendar_period_unchanged(self):
        rng = np.random.default_rng(2)
        t = np.arange(24 * 60)
        y = 100 * (1 + 0.5 * np.sin(2 * np.pi * t / 24)) + rng.standard_normal(len(t))
        assert _select_period(y, len(y), "H")[0] == 24


class TestScaleEquivariance:
    @pytest.mark.parametrize("a", [1e-4, 0.01, 100.0, 1e4])
    def test_forecast_scales_with_input(self, a):
        rng = np.random.default_rng(0)
        t = np.arange(2000)
        y = (1 + 0.5 * np.sin(2 * np.pi * t / 24)) * (1 + 0.1 * rng.standard_normal(2000))
        y = (y - y.mean()) / y.std()
        base = forecast(y, 96, "H", n_samples=50, seed=0)
        scaled = forecast(a * y, 96, "H", n_samples=50, seed=0)
        np.testing.assert_allclose(scaled / a, base, rtol=1e-8, atol=1e-8)


class TestLowerClip:
    def test_downtrend_can_go_below_past_minimum(self):
        rng = np.random.default_rng(1)
        n = 24 * 60
        t = np.arange(n)
        y = np.linspace(200, 40, n) * (1 + 0.5 * np.sin(2 * np.pi * t / 24))
        y = y * (1 + 0.03 * rng.standard_normal(n))
        s = forecast(y, 24 * 14, "H", n_samples=100, seed=0)
        assert np.median(s, axis=0).min() < y.min()
        assert s.min() >= 0.0


class TestShortSeries:
    @pytest.mark.parametrize("n,freq,P", [(36, "M", 12), (21, "D", 7)])
    def test_shape_used_from_three_periods(self, n, freq, P):
        rng = np.random.default_rng(0)
        t = np.arange(n)
        y = 100 + 40 * np.sin(2 * np.pi * t / P) + 5 * rng.standard_normal(n)
        assert _used_period(y, P, freq) == P
