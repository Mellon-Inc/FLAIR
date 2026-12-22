"""Tests for the period nominated by the periodogram (``_spectral_period``)."""

import numpy as np
import pytest

from flaircast import forecast, forecast_many
from flaircast._period import _select_period, _spectral_period


def _cycle(P, n, seed=0, noise=3.0):
    t = np.arange(n)
    eps = np.random.default_rng(seed).standard_normal(n)
    return 100 + 30 * np.sin(2 * np.pi * t / P) + noise * eps


@pytest.mark.parametrize("P,cal", [(17, [24, 168]), (45, [6, 144]), (11, [])])
def test_non_calendar_cycle_is_selected(P, cal):
    y = _cycle(P, P * 60)[None]
    assert _spectral_period(y, cal)[0][0] == P
    assert _select_period(y, cal)[0] == P


@pytest.mark.parametrize("P,n", [(100, 1050), (75, 1000), (50, 1130), (31, 500), (200, 3000)])
def test_long_cycle_between_the_bins_is_found_exactly(P, n):
    # round(n / k) misses these: 1050 / 11 = 95, 1050 / 10 = 105.
    assert _select_period(_cycle(P, n)[None], [24, 168])[0] == P


@pytest.mark.parametrize("P", [20, 50, 100])
def test_cycle_that_fits_three_times_is_found(P):
    Y = np.stack([_cycle(P, 3 * P, seed=s) for s in range(50)])
    assert np.mean(_select_period(Y, []) == P) > 0.9


def test_position_beyond_half_a_bin_is_not_cut_off():
    # 5.45 cycles: whitening can put the peak in bin 6 although bin 5 is nearer.
    e = np.random.default_rng(0)
    t = np.arange(545) + e.uniform(0, 100, (100, 1))
    Y = 100 + 10 * np.sin(2 * np.pi * t / 100) + e.standard_normal((100, 545))
    p = _spectral_period(Y, [24, 168])[0]
    assert set(p.tolist()) <= {0, 100}  # 0: the peak does not count
    assert np.mean(p == 100) > 0.6


def test_23_hours_is_told_from_24_after_two_weeks():
    # 552 hours are 24 cycles of 23 hours and 23 cycles of 24: half a bin apart after 276.
    for n in range(336, 1200, 24):
        assert _select_period(_cycle(23, n)[None], [24, 168])[0] == 23
        assert _select_period(_cycle(24, n)[None], [24, 168])[0] == 24


def test_rows_with_different_peaks_are_independent():
    cycles = (100, 45, 24, 17, 95)
    Y = np.stack([_cycle(P, 1050, seed=P) for P in cycles])
    alone = [_select_period(y[None], [24, 168])[0] for y in Y]
    assert alone == list(cycles)
    assert _select_period(Y, [24, 168]).tolist() == alone


def test_calendar_cycle_is_unchanged():
    y = _cycle(24, 24 * 60)[None]
    assert _spectral_period(y, [24, 168])[0][0] == 0
    assert _select_period(y, [24, 168])[0] == 24


@pytest.mark.parametrize("P", [12, 48])
def test_harmonics_and_multiples_of_the_calendar_are_dropped(P):
    assert _spectral_period(_cycle(P, 2400)[None], [24])[0][0] == 0


def test_neighbour_of_a_calendar_period_is_dropped():
    # 1000 / 144 is no whole number of cycles: the peak bin reads 1000 / 7 = 143.
    t = np.arange(1000)
    e = np.random.default_rng(0).standard_normal((30, 1000))
    Y = 100 + 20 * np.sin(2 * np.pi * t / 144) + 8 * e
    assert not _spectral_period(Y, [6, 144])[0].any()


def test_search_uses_the_scored_window():
    old = 100 + 30 * np.sin(2 * np.pi * np.arange(20000) / 17)
    y = np.concatenate([old, _cycle(13, 12000)])[None]
    assert _select_period(y, [24, 168])[0] == 13


def test_noise_and_random_walks_nominate_almost_nothing():
    e = np.random.default_rng(1).standard_normal((400, 1000))
    for Y in (e, np.cumsum(e, axis=1)):
        assert np.count_nonzero(_spectral_period(Y, [24, 168])[0]) <= 4
        assert set(_select_period(Y, [24, 168]).tolist()) <= {1, 24, 168}


def test_growth_without_a_cycle_is_not_folded():
    e = np.random.default_rng(2).standard_normal((2000, 30))
    Y = 100 * np.exp(np.cumsum(0.05 + 0.03 * e, axis=1))
    assert np.mean(_select_period(Y, []) > 1) < 0.01


@pytest.mark.parametrize("n", [1, 5, 6, 7, 20])
def test_degenerate_series(n):
    Y = np.stack([np.zeros(n), np.full(n, 0.1), 1e6 + 0.1 * np.arange(n)])
    assert not _spectral_period(Y, [])[0].any()
    assert (_select_period(Y, []) == 1).all()


def test_found_period_is_independent_of_units_and_offset():
    y = _cycle(17, 1000)
    Y = np.stack([y, 1e-4 * y, 1e4 * y, y - 500])
    assert (_select_period(Y, [24, 168]) == 17).all()


def test_forecast_uses_the_found_cycle_and_matches_forecast_many():
    ys = [_cycle(P, 1000, seed=P) for P in (17, 24, 13)] + [np.arange(1000.0)]
    many = forecast_many(ys, 34, "H", n_samples=50, seeds=[0, 1, 2, 3])
    for i, y in enumerate(ys):
        np.testing.assert_allclose(many[i], forecast(y, 34, "H", 50, i), rtol=1e-9)
    truth = 100 + 30 * np.sin(2 * np.pi * np.arange(1000, 1034) / 17)
    assert np.abs(np.median(many[0], axis=0) - truth).mean() < 4
