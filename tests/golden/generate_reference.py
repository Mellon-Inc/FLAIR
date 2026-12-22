#!/usr/bin/env python3
"""Generate the snapshots of `test_reference.py` from the one-series implementation.

`forecast()` used to be a separate implementation that handled one series at a
time.  Its last version (commit 7c5b8bc) is the independent reference for the
pipeline on stacks, so these snapshots come from that commit and must not be
regenerated from the current code:

    git worktree add /tmp/reference 7c5b8bc
    PYTHONPATH=/tmp/reference python tests/golden/generate_reference.py
"""

import os

import numpy as np

from flaircast import forecast

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")


def _season(seed, n, period, noise=3.0):
    t = np.arange(n, dtype=float)
    return (
        100 + 20 * np.sin(2 * np.pi * t / period) + np.random.RandomState(seed).normal(0, noise, n)
    )


def _exog(seed, n, k):
    return np.random.RandomState(seed).normal(0, 1, (n, k))


def cases():
    """Yield ``(name, y, horizon, freq, X_hist, X_future)``."""
    y, x = _season(1, 200, 7), _exog(2, 214, 2)
    y[:200] += 5 * x[:200, 0]
    yield "exog", y, 14, "D", x[:200], x[200:]

    x = _exog(3, 132, 3)
    x[5:9, 0], x[125, 1], x[:, 2] = np.nan, np.nan, 3.0
    yield "exog_nan_constant", _season(4, 120, 12), 12, "M", x[:120], x[120:]

    x = _exog(5, 312, 1)
    x[300:] = np.nan
    yield "exog_future_missing_1d", _season(6, 300, 24), 12, "H", x[:300, 0], x[300:, 0]

    yield "two_seasonalities", _season(7, 1000, 24) + _season(8, 1000, 168), 48, "H", None, None
    yield "more_than_500_cycles", _season(9, 4100, 7), 14, "D", None, None

    r = np.random.RandomState(10)
    yield (
        "sparse_counts",
        (r.rand(150) < 0.15) * r.poisson(4, 150).astype(float),
        12,
        "M",
        None,
        None,
    )
    yield "counts", r.poisson(6, 210).astype(float), 14, "D", None, None

    # Cycles whose total rounds to zero after the shift.
    t = np.arange(120)
    y = 1e17 + np.where((t // 12) % 2 == 0, 0.0, 64.0 * r.randint(1, 9, 120))
    yield "zero_cycles", y, 12, "M", None, None

    y = _season(11, 160, 7)
    y[:60] = np.nan
    yield "leading_nan", y, 7, "D", None, None
    yield "all_nan", np.full(60, np.nan), 6, "M", None, None
    yield "one_point", np.array([5.0]), 4, "D", None, None
    yield "large_offset", -1e8 + _season(12, 240, 24), 24, "H", None, None
    yield "large_values", 1e75 * (50 + 10 * np.sin(2 * np.pi * t / 12)), 12, "M", None, None


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, y, horizon, freq, xh, xf in cases():
        samples = forecast(y, horizon, freq, n_samples=20, seed=42, X_hist=xh, X_future=xf)
        exog = {} if xh is None else {"X_hist": xh, "X_future": xf}
        path = os.path.join(OUT, f"{name}.npz")
        np.savez_compressed(path, y=y, horizon=horizon, freq=freq, samples=samples, **exog)
        print(f"  saved {name}.npz  finite={np.isfinite(samples).all()}")


if __name__ == "__main__":
    main()
