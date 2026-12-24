"""Tests for cycles that fit neither the folded period nor its multiples."""

import numpy as np
import pytest

from flaircast import forecast, forecast_many
from flaircast._period import _foreign_cycles, _select_period

N, H = 56 * 24, 168
T = np.arange(N + H)


def _day(seed, noise=1.0):
    rng = np.random.default_rng(seed)
    return 50 + 10 * np.sin(2 * np.pi * (T / 24 + rng.random())) + noise * rng.normal(size=N + H)


def _error(y):
    return np.mean(np.abs(np.median(forecast(y[:N], H, "H", seed=0), axis=0) - y[N:]))


@pytest.mark.parametrize("q", [17, 30, 36, 60, 100])
@pytest.mark.parametrize("size", [3, 8, 20])
def test_second_cycle_is_forecast_next_to_the_day(q, size):
    err = np.mean([_error(_day(s) + size * np.sin(2 * np.pi * (T / q + s / 5))) for s in range(5)])
    assert err < 1.3  # 0.80 is the noise alone


def test_two_foreign_cycles():
    y = _day(0) + 6 * np.sin(2 * np.pi * T / 60) + 4 * np.sin(2 * np.pi * T / 17)
    assert _error(y) < 1.3


@pytest.mark.parametrize("seed", range(5))
def test_nothing_is_taken_out_of_a_plain_series(seed):
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(size=N + H))
    week = 5 * np.sin(2 * np.pi * T / 168)
    Y = np.stack([_day(seed), _day(seed) + week, walk, rng.normal(size=N + H)])[:, :N]
    past, future = _foreign_cycles(Y, _select_period(Y, [24, 168]), [24, 168], H)
    assert not past.any()
    assert not future.any()


def test_exactly_periodic_series_ends_the_search():
    y = np.round(_day(0, noise=0.0) + 5 * np.sin(2 * np.pi * T / 60), 12)
    assert _error(y) < 0.3  # 56 days are not a whole number of 60-hour cycles


def test_does_not_depend_on_the_other_series():
    ys = [_day(s)[:N] + 8 * np.sin(2 * np.pi * T[:N] / q) for s, q in enumerate((60, 100, 24, 17))]
    many = forecast_many(ys, H, "H", seeds=0)
    for y, out in zip(ys, many):
        np.testing.assert_allclose(out, forecast(y, H, "H", seed=0), rtol=0, atol=1e-7)
