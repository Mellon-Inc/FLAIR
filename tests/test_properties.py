"""Property-based tests using Hypothesis."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from flaircast import forecast
from flaircast._frequency import _get_period

# Keep tests fast: small arrays, few examples
_y_elements = st.one_of(
    st.floats(min_value=-1000, max_value=1000, allow_nan=False, allow_infinity=False),
    st.just(float("nan")),
)
_y_strategy = arrays(
    dtype=np.float64,
    shape=st.integers(min_value=3, max_value=200),
    elements=_y_elements,
)
_freq_strategy = st.sampled_from(
    ["10S", "S", "T", "5T", "10T", "15T", "30T", "2H", "H", "D", "W", "M", "Q", "A", "Y"]
)


class TestProperties:
    @given(y=_y_strategy, freq=_freq_strategy)
    @settings(max_examples=30, deadline=30000)
    def test_output_shape_always_correct(self, y, freq):
        horizon = max(1, _get_period(freq))
        n_samples = 5
        result = forecast(y, horizon, freq, n_samples=n_samples)
        assert result.shape == (n_samples, horizon)

    @given(y=_y_strategy, freq=_freq_strategy)
    @settings(max_examples=30, deadline=30000)
    def test_no_nan_in_output(self, y, freq):
        horizon = max(1, _get_period(freq))
        result = forecast(y, horizon, freq, n_samples=5)
        assert not np.any(np.isnan(result))

    @given(y=_y_strategy, freq=_freq_strategy)
    @settings(max_examples=30, deadline=30000)
    def test_no_inf_in_output(self, y, freq):
        horizon = max(1, _get_period(freq))
        result = forecast(y, horizon, freq, n_samples=5)
        assert not np.any(np.isinf(result))

    @given(y=_y_strategy, freq=_freq_strategy)
    @settings(max_examples=30, deadline=30000)
    def test_dtype_is_float64(self, y, freq):
        horizon = max(1, _get_period(freq))
        result = forecast(y, horizon, freq, n_samples=5)
        assert result.dtype == np.float64


def test_level_that_oscillates_out_of_step_with_the_season():
    """The daily totals of a 100-hour cycle are no weekly season (γ < 0).

    Cutting γ at zero without solving again left δ at its bound, and the
    forecast alternated between two values far outside the series.
    """
    t = np.arange(56 * 24 + 168)
    errors = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        y = 50 + 10 * np.sin(2 * np.pi * t / 24) + 8 * np.sin(2 * np.pi * (t / 100 + rng.random()))
        y += rng.normal(size=len(t))
        point = np.median(forecast(y[:-168], 168, "H", seed=0), axis=0)
        errors.append(np.mean(np.abs(point - y[-168:])))
    assert np.mean(errors) < 6.5  # 5.1 is the mean size of the 100-hour cycle, it was 19
