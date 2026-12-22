"""Period selection must not depend on the units of the series."""

import numpy as np
import pytest

from flaircast._frequency import _get_period, _get_periods
from flaircast._period import _period_candidates, _select_period


def _period(y: np.ndarray, freq: str) -> int:
    """The period selected for one series."""
    candidates = _period_candidates(len(y), _get_period(freq), _get_periods(freq))
    return int(_select_period(y[None], candidates)[0])


@pytest.mark.parametrize("a", [1e-4, 1e-2, 1e2, 1e4])
def test_selected_period_is_scale_invariant(a: float) -> None:
    # In v0.6.1 multiplying this series by 100 moved the selected period
    # from 24 to 168, because candidates are scored on different T.
    rng = np.random.default_rng(0)
    t = np.arange(2000)
    y = (1 + 0.5 * np.sin(2 * np.pi * t / 24)) * (1 + 0.1 * rng.standard_normal(2000))
    y = (y - y.mean()) / y.std()
    assert _period(a * y, "H") == _period(y, "H") == 24


@pytest.mark.parametrize("c", [0.1, 1.1, 7.3])
def test_constant_series_has_no_period(c: float) -> None:
    y = np.full(1440, c)
    assert _period(y, "H") == 1
