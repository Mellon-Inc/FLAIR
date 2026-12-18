"""Period selection must not depend on the units of the series."""

import numpy as np
import pytest

from flaircast._period import _select_period


@pytest.mark.parametrize("a", [1e-4, 1e-2, 1e2, 1e4])
def test_selected_period_is_scale_invariant(a: float) -> None:
    # In v0.6.1 multiplying this series by 100 moved the selected period
    # from 24 to 168, because candidates are scored on different T.
    rng = np.random.default_rng(0)
    t = np.arange(2000)
    y = (1 + 0.5 * np.sin(2 * np.pi * t / 24)) * (1 + 0.1 * rng.standard_normal(2000))
    y = (y - y.mean()) / y.std()
    assert _select_period(a * y, 2000, "H")[0] == _select_period(y, 2000, "H")[0] == 24


@pytest.mark.parametrize("c", [0.1, 1.1, 7.3])
def test_constant_series_has_no_period(c: float) -> None:
    y = np.full(1440, c)
    assert _select_period(y, 1440, "H")[0] == 1
