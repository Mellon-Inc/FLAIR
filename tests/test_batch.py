"""Tests for flaircast.forecast_many(): the batched pipeline reproduces forecast()."""

import numpy as np
import pytest

from flaircast import forecast, forecast_many

N_SAMPLES = 20


def _series(seed, n, period, level=100.0, amp=20.0, noise=3.0, trend=0.0):
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=float)
    return level + trend * t + amp * np.sin(2 * np.pi * t / period) + rng.normal(0, noise, n)


def _assert_same(out, ref):
    """Equal up to floating-point rounding (stacked linear algebra adds in another order)."""
    assert out.shape == ref.shape
    scale = max(float(np.abs(ref).max()), 1.0)
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6 * scale)


def _check_against_forecast(ys, horizon, freq):
    seeds = list(range(100, 100 + len(ys)))
    outs = forecast_many(ys, horizon, freq, n_samples=N_SAMPLES, seeds=seeds)
    assert len(outs) == len(ys)
    for y, seed, out in zip(ys, seeds, outs):
        _assert_same(out, forecast(y, horizon, freq, n_samples=N_SAMPLES, seed=seed))


# (freq, period of the generated signal, horizon, series lengths)
CASES = [
    ("H", 24, 48, [500, 500, 500, 336, 96, 30]),
    ("15T", 96, 24, [960, 960, 400]),
    ("D", 7, 14, [200, 200, 150, 60, 12]),
    ("W", 52, 13, [260, 260, 156, 80]),
    ("M", 12, 12, [120, 120, 120, 60, 30, 9]),
    ("Q", 4, 8, [40, 40, 24, 10]),
    ("Y", 1, 6, [30, 30, 12, 5]),
]


class TestMatchesForecast:
    @pytest.mark.parametrize("freq,period,horizon,lengths", CASES)
    def test_seasonal_series(self, freq, period, horizon, lengths):
        ys = [_series(i, n, max(period, 2), trend=0.05 * i) for i, n in enumerate(lengths)]
        _check_against_forecast(ys, horizon, freq)

    def test_two_seasonalities(self):
        """Hourly data with a weekly pattern on the daily Level (Shape₂ path)."""
        t = np.arange(24 * 7 * 12, dtype=float)
        ys = []
        for i in range(4):
            rng = np.random.RandomState(i)
            week = 1.0 + 0.3 * np.sin(2 * np.pi * t / 168 + i)
            ys.append((100 + 30 * np.sin(2 * np.pi * t / 24)) * week + rng.normal(0, 2, len(t)))
        _check_against_forecast(ys, 48, "H")

    def test_count_series_stay_integer(self):
        rng = np.random.RandomState(0)
        rate = 3.0 + 2.0 * np.sin(np.arange(140) / 7.0)
        ys = [rng.poisson(rate).astype(float) for _ in range(5)]
        ys.append(np.zeros(140))
        outs = forecast_many(ys, 14, "D", n_samples=N_SAMPLES, seeds=7)
        for y, out in zip(ys, outs):
            _assert_same(out, forecast(y, 14, "D", n_samples=N_SAMPLES, seed=7))
            np.testing.assert_array_equal(out, np.round(out))
            assert out.min() >= 0.0

    def test_edge_cases_in_one_call(self):
        rng = np.random.RandomState(1)
        nan_inside = _series(2, 120, 7)
        nan_inside[[3, 40, 41, 119]] = np.nan
        nan_heavy = _series(3, 120, 7)
        nan_heavy[rng.rand(120) < 0.3] = np.nan
        ys = [
            nan_inside,
            nan_heavy,
            np.full(120, np.nan),
            np.full(120, 42.0),
            -50.0 + _series(4, 120, 7, level=0.0),
            1e12 + rng.normal(0, 1e10, 120),
            np.array([10.0, 12.0]),
            np.array([10.0, 12.0, 11.0, 13.0, 12.5]),
            np.array([5.0]),
        ]
        seeds = list(range(len(ys)))
        outs = forecast_many(ys, 7, "D", n_samples=N_SAMPLES, seeds=seeds)
        for y, seed, out in zip(ys, seeds, outs):
            assert np.all(np.isfinite(out))
            _assert_same(out, forecast(y, 7, "D", n_samples=N_SAMPLES, seed=seed))

    def test_leverage_one_in_the_level_ridge(self):
        """A spike in a handful of points puts a leverage at 1 to within rounding.

        The leave-one-out residual is then a ratio of rounding errors, so the
        series has to go through forecast() itself to give the same numbers.
        """
        cases = [(8, 7, 7, "15min"), (5, 3, 400, "15T")]
        for n, pos, horizon, freq in cases:
            y = np.full(n, 5.0)
            y[pos] = 500.0
            out = forecast_many([y], horizon, freq, n_samples=N_SAMPLES, seeds=[3])[0]
            _assert_same(out, forecast(y, horizon, freq, n_samples=N_SAMPLES, seed=3))


class TestBatching:
    def test_result_does_not_depend_on_the_batch(self):
        ys = [_series(i, 300, 24) for i in range(6)] + [_series(9, 200, 24)]
        seeds = list(range(len(ys)))
        together = forecast_many(ys, 24, "H", n_samples=N_SAMPLES, seeds=seeds)
        for y, seed, out in zip(ys, seeds, together):
            alone = forecast_many([y], 24, "H", n_samples=N_SAMPLES, seeds=[seed])[0]
            _assert_same(out, alone)

    def test_order_is_the_input_order(self):
        ys = [_series(i, n, 12, level=10.0 ** (i + 1)) for i, n in enumerate([60, 120, 60, 36])]
        outs = forecast_many(ys, 6, "M", n_samples=N_SAMPLES, seeds=0)
        for y, out in zip(ys, outs):
            assert out.shape == (N_SAMPLES, 6)
            assert 0.2 * y.mean() < np.median(out) < 5 * y.mean()

    def test_empty_input(self):
        assert forecast_many([], 6, "M") == []


class TestSeeds:
    def test_same_seeds_same_output(self):
        ys = [_series(i, 120, 12) for i in range(3)]
        a = forecast_many(ys, 12, "M", n_samples=N_SAMPLES, seeds=[1, 2, 3])
        b = forecast_many(ys, 12, "M", n_samples=N_SAMPLES, seeds=[1, 2, 3])
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_one_seed_for_all_series(self):
        ys = [_series(i, 120, 12) for i in range(3)]
        a = forecast_many(ys, 12, "M", n_samples=N_SAMPLES, seeds=5)
        b = forecast_many(ys, 12, "M", n_samples=N_SAMPLES, seeds=[5, 5, 5])
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_different_seeds_different_output(self):
        y = _series(0, 120, 12)
        a, b = forecast_many([y, y], 12, "M", n_samples=N_SAMPLES, seeds=[1, 2])
        assert not np.array_equal(a, b)

    def test_unseeded_runs(self):
        out = forecast_many([_series(0, 120, 12)], 12, "M", n_samples=N_SAMPLES)[0]
        assert out.shape == (N_SAMPLES, 12)
        assert np.all(np.isfinite(out))

    def test_seed_count_mismatch_raises(self):
        ys = [_series(i, 120, 12) for i in range(3)]
        with pytest.raises(ValueError, match="seeds"):
            forecast_many(ys, 12, "M", seeds=[1, 2])


class TestValidation:
    def test_bad_series_raises_like_forecast(self):
        with pytest.raises(ValueError):
            forecast_many([np.ones((3, 3))], 6, "M")
        with pytest.raises(ValueError):
            forecast_many([np.array([])], 6, "M")
        with pytest.raises(ValueError):
            forecast_many([np.ones(30)], 0, "M")
