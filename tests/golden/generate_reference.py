#!/usr/bin/env python3
"""Generate the snapshots of `test_reference.py` from the one-series implementation.

`forecast()` used to be a separate implementation that handled one series at a
time.  Its last version (commit 7c5b8bc) is the independent reference for the
pipeline on stacks.  The Level equation and Shape₂ have changed since, so
`_new_level` puts the new ones into that implementation, written for one
series.  The snapshots must not be regenerated from the current code:

    git worktree add /tmp/reference 7c5b8bc
    PYTHONPATH=/tmp/reference python tests/golden/generate_reference.py
"""

import os

import numpy as np

import flaircast._forecast as pipeline
from flaircast import forecast

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")


def _new_level():
    """Level equation without a trend, bounded lags, and Shape₂ shrunk by its noise.

    Exogenous variables enter by their change from the cycle before and their
    previous value.  Not covered: series of three points, and the guard that
    counts two features per exogenous variable.
    """
    design, ridge, lags = pipeline._build_level_design, pipeline._ridge_sa, {}
    scale = pipeline._standardize_exog

    def build(L, X_L_std, n_complete, max_cp, n_train, nb, base, n_exog, start):
        X, y, is_diff, nf, total = design(
            L, X_L_std, n_complete, max_cp, n_train, nb, base, 2 * n_exog, start
        )
        lags.update(diff=is_diff, season=is_diff and max_cp >= 2)
        if lags["season"]:
            X[:, 3] += X[:, 2]  # L(t - s) - L(t - 1)
        return X, y, is_diff, nf, total

    def fit(X, y):
        # No regressor in time: column 1 is left out of the fit.
        X = np.delete(X, 1, axis=1)
        theta, loo, w, Vt, s, d = ridge(X, y)
        # A lag that comes out negative leaves the equation, and the rest is solved again.
        kept = [1, 2][: 1 + lags["season"]] if lags["diff"] else []
        while any(theta[j] < 0 for j in kept):
            X = X.copy()
            X[:, [j for j in kept if theta[j] < 0]] = 0.0
            kept = [j for j in kept if theta[j] >= 0]
            theta, loo, w, Vt, s, d = ridge(X, y)
        theta, Vt = np.insert(theta, 1, 0.0), np.insert(Vt, 1, 0.0, axis=1)
        if lags["diff"]:
            theta[2] = min(max(theta[2], 0.0), 2.0)
        if lags["season"]:
            theta[3] = min(max(theta[3], 0.0), 1.0 - theta[2] / 2)
            # Back to the columns -L(t - 1) and L(t - s).
            theta[2] += theta[3]
            Vt[:, 2] += Vt[:, 3]
        return theta, loo, w, Vt, s, d

    def shape2(L, cp, n_complete):
        seasons = n_complete // cp
        if seasons < 2:
            return None
        if L.mean() < 1e-10:
            return np.ones(cp)
        first = n_complete - seasons * cp
        rows = [L[first + i * cp : first + (i + 1) * cp] / L.mean() for i in range(seasons)]
        slope = np.gradient([r.mean() for r in rows]) / cp
        ramp = np.arange(cp) - (cp - 1) / 2
        dev = [r - r.mean() - b * ramp for r, b in zip(rows, slope)]
        mean = sum(dev) / seasons
        noise = sum(((d - mean) ** 2).sum() for d in dev) / (seasons - 1) / seasons
        size = (mean**2).sum()
        weight = max(0.0, 1.0 - noise / size) if size > 1e-30 else 0.0
        S2 = np.maximum(1.0 + weight * mean, 1e-6)
        S2 /= S2.mean()
        # Position 0 is the first cycle of the history.
        return np.array([S2[(j - first) % cp] for j in range(cp)])

    def exog(X_hist, X_future, start):
        X_hist, X_future = scale(X_hist, X_future, start)
        # The row of the first cycle has no cycle before it and is not used.
        past = [np.r_[0 * x, 0 * x] for x in X_hist[:1]]
        past += [np.r_[b - a, a] for a, b in zip(X_hist, X_hist[1:])]
        ahead = [np.r_[b - a, a] for a, b in zip([X_hist[-1], *X_future], X_future)]
        return np.array(past), np.array(ahead)

    pipeline._standardize_exog = exog
    pipeline._build_level_design = build
    pipeline._ridge_sa = fit
    pipeline._compute_shape2 = shape2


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
    _new_level()
    os.makedirs(OUT, exist_ok=True)
    for name, y, horizon, freq, xh, xf in cases():
        samples = forecast(y, horizon, freq, n_samples=20, seed=42, X_hist=xh, X_future=xf)
        exog = {} if xh is None else {"X_hist": xh, "X_future": xf}
        path = os.path.join(OUT, f"{name}.npz")
        np.savez_compressed(path, y=y, horizon=horizon, freq=freq, samples=samples, **exog)
        print(f"  saved {name}.npz  finite={np.isfinite(samples).all()}")


if __name__ == "__main__":
    main()
