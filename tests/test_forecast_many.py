"""Tests for flaircast.forecast_many(): many series per call, each forecast as by forecast()."""

import numpy as np
import pytest

from flaircast import forecast, forecast_many

N_SAMPLES = 20


def _series(seed, n, period, level=100.0, amp=20.0, noise=3.0, trend=0.0):
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=float)
    return level + trend * t + amp * np.sin(2 * np.pi * t / period) + rng.normal(0, noise, n)


def _assert_same(out, ref):
    """Equal up to the last bits (a forecast must not depend on the other series)."""
    assert out.shape == ref.shape
    scale = max(float(np.abs(ref).max()), 1.0)
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-9 * scale)


def _check_against_forecast(ys, horizon, freq, X_hist=None, X_future=None):
    seeds = list(range(100, 100 + len(ys)))
    outs = forecast_many(
        ys, horizon, freq, n_samples=N_SAMPLES, seeds=seeds, X_hist=X_hist, X_future=X_future
    )
    assert len(outs) == len(ys)
    for i, (y, seed, out) in enumerate(zip(ys, seeds, outs)):
        xh = None if X_hist is None else X_hist[i]
        xf = None if X_future is None else X_future[i]
        ref = forecast(y, horizon, freq, n_samples=N_SAMPLES, seed=seed, X_hist=xh, X_future=xf)
        _assert_same(out, ref)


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
        nan_recent = _series(5, 120, 7)
        nan_recent[40:] = np.nan
        ys = [
            nan_inside,
            nan_heavy,
            nan_recent,
            np.full(120, np.nan),
            np.full(120, 42.0),
            -50.0 + _series(4, 120, 7, level=0.0),
            1e12 + rng.normal(0, 1e10, 120),
            -1e8 + _series(6, 120, 7),
            np.array([10.0, 12.0]),
            np.array([10.0, 12.0, 11.0, 13.0, 12.5]),
            np.array([5.0]),
        ]
        seeds = list(range(len(ys)))
        outs = forecast_many(ys, 7, "D", n_samples=N_SAMPLES, seeds=seeds)
        for y, seed, out in zip(ys, seeds, outs):
            assert np.all(np.isfinite(out))
            _assert_same(out, forecast(y, 7, "D", n_samples=N_SAMPLES, seed=seed))


class TestExogenous:
    def test_series_with_and_without_exog_in_one_call(self):
        rng = np.random.RandomState(0)
        ys, X_hist, X_future = [], [], []
        for i, (n, k) in enumerate([(200, 2), (200, 0), (200, 2), (150, 1), (200, 3), (40, 1)]):
            x = rng.normal(0, 1, (n + 14, max(k, 1)))
            ys.append(_series(i, n, 7) + 5.0 * x[:n, 0] * (k > 0))
            X_hist.append(x[:n, :k] if k else None)
            X_future.append(x[n:, :k] if k else None)
        _check_against_forecast(ys, 14, "D", X_hist, X_future)

    def test_exog_moves_the_forecast(self):
        rng = np.random.RandomState(1)
        x = rng.normal(0, 1, 214)
        y = _series(0, 200, 7, noise=1.0) + 10.0 * x[:200]
        lo, hi = forecast_many(
            [y, y],
            14,
            "D",
            n_samples=200,
            seeds=0,
            X_hist=[x[:200], x[:200]],
            X_future=[np.full(14, -2.0), np.full(14, 2.0)],
        )
        assert np.median(hi) > np.median(lo)

    def test_nan_in_exog_is_interpolated(self):
        rng = np.random.RandomState(2)
        x = rng.normal(0, 1, (134, 2))
        x[rng.rand(134, 2) < 0.1] = np.nan
        x[120:, 1] = np.nan  # a future column without any value
        ys = [_series(i, 120, 7) for i in range(2)]
        _check_against_forecast(ys, 14, "D", [x[:120], x[:120]], [x[120:], x[120:]])

    def test_only_one_of_the_two_raises(self):
        y = _series(0, 120, 7)
        with pytest.raises(ValueError, match="together"):
            forecast_many([y], 7, "D", X_hist=[np.ones(120)])
        with pytest.raises(ValueError, match="together"):
            forecast_many([y], 7, "D", X_hist=[np.ones(120)], X_future=[None])

    def test_entry_count_mismatch_raises(self):
        ys = [_series(i, 120, 7) for i in range(2)]
        with pytest.raises(ValueError, match="entries"):
            forecast_many(ys, 7, "D", X_hist=[np.ones(120)], X_future=[np.ones(7)])

    def test_wrong_length_raises(self):
        y = _series(0, 120, 7)
        with pytest.raises(ValueError, match="X_hist length"):
            forecast_many([y], 7, "D", X_hist=[np.ones(100)], X_future=[np.ones(7)])


class TestBatching:
    def test_result_does_not_depend_on_the_batch(self):
        ys = [_series(i, 300, 24) for i in range(6)] + [_series(9, 200, 24)]
        seeds = list(range(len(ys)))
        together = forecast_many(ys, 24, "H", n_samples=N_SAMPLES, seeds=seeds)
        reversed_ = forecast_many(ys[::-1], 24, "H", n_samples=N_SAMPLES, seeds=seeds[::-1])
        for y, seed, out, rev in zip(ys, seeds, together, reversed_[::-1]):
            alone = forecast_many([y], 24, "H", n_samples=N_SAMPLES, seeds=[seed])[0]
            _assert_same(out, alone)
            _assert_same(rev, alone)

    def test_long_series_do_not_depend_on_the_batch(self):
        # Exact ties between Shape windows: the choice hangs on the last bit of
        # a sum over more elements than NumPy's iterator buffer holds.
        y = np.tile(20 + 10 * np.random.RandomState(0).rand(48), 200)
        outs = forecast_many([y] * 14, 24, "H", n_samples=5, seeds=0)
        alone = forecast(y, 24, "H", n_samples=5, seed=0)
        for out in outs:
            np.testing.assert_array_equal(out, alone)

    def test_order_is_the_input_order(self):
        ys = [_series(i, n, 12, level=10.0 ** (i + 1)) for i, n in enumerate([60, 120, 60, 36])]
        outs = forecast_many(ys, 6, "M", n_samples=N_SAMPLES, seeds=0)
        for y, out in zip(ys, outs):
            assert out.shape == (N_SAMPLES, 6)
            assert 0.2 * y.mean() < np.median(out) < 5 * y.mean()

    def test_inputs_are_not_modified(self):
        y = _series(0, 120, 7)
        y[[5, 60]] = np.nan
        x = np.random.RandomState(0).normal(0, 1, (127, 1))
        x[3] = np.nan
        y0, x0 = y.copy(), x.copy()
        forecast_many(
            [y], 7, "D", n_samples=N_SAMPLES, seeds=0, X_hist=[x[:120]], X_future=[x[120:]]
        )
        np.testing.assert_array_equal(y, y0)
        np.testing.assert_array_equal(x, x0)

    def test_empty_input(self):
        assert forecast_many([], 6, "M") == []

    def test_result_does_not_depend_on_the_blocks(self, monkeypatch):
        # Work is cut into row blocks sized for the CPU cache; two rows per
        # block must give the very same numbers as one block for all.
        import flaircast._forecast as pipeline
        import flaircast._level as level

        ys = [_series(i, n, 12, trend=0.03 * i) for i, n in enumerate([120] * 7 + [96] * 4)]
        x = [np.random.RandomState(i).normal(0, 1, (len(y) + 6, 2)) for i, y in enumerate(ys)]
        kwargs = dict(
            n_samples=N_SAMPLES,
            seeds=list(range(len(ys))),
            X_hist=[a[:-6] if i % 2 else None for i, a in enumerate(x)],
            X_future=[a[-6:] if i % 2 else None for i, a in enumerate(x)],
        )
        whole = forecast_many(ys, 6, "M", **kwargs)

        def pairs(n_rows, elems_per_row, budget=0):
            return [slice(i, i + 2) for i in range(0, n_rows, 2)]

        monkeypatch.setattr(pipeline, "_blocks", pairs)
        monkeypatch.setattr(level, "_blocks", pairs)
        for out, ref in zip(forecast_many(ys, 6, "M", **kwargs), whole):
            np.testing.assert_array_equal(out, ref)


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

    def test_arguments_are_checked_without_any_series(self):
        with pytest.raises(ValueError):
            forecast_many([], 0, "M")
        with pytest.raises(TypeError):
            forecast_many([], 6, 5)

    def test_infinite_value_raises(self):
        y = np.ones(30)
        y[10] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            forecast_many([np.ones(30), y], 6, "M")
