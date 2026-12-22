"""FLAIR: Factored Level And Interleaved Ridge.

A single-equation time series forecasting method that separates
WHAT (level) from HOW (shape) via period-aligned matrix reshaping.

    y(phase, period) = Level(period) × Shape(phase)

Level is forecast by Ridge regression with LOOCV soft-average.
Shape is the frozen average of within-period proportions over the
last K complete periods, with K read from the variogram of those
proportions (no learning, no context conditioning).

The period is chosen by MDL among the calendar periods of the frequency
and one period found in the data (the strongest periodogram peak, which
also pays for the search).

Secondary periodicity in Level is handled by Shape₂ deseasonalization:
the proportional decomposition is applied recursively, with the raw
Shape₂ estimate shrunk toward a BIC-selected prior (first harmonic
or flat) via empirical Bayes — the same MDL principle used for
primary period selection.

When data has too few complete periods for a stable Ridge (fewer than 7,
or two more per exogenous column), FLAIR degenerates to P=1 (Ridge on raw
series) — no separate fallback model needed.

Prediction intervals combine two sources.  Level paths are a bootstrap
of the Ridge LOOCV residuals, widened per horizon step by the LWCP
leverages.  Phase noise is sampled, one historical period per path,
from the relative residuals of the Level × Shape fit, centred per phase.

One Ridge. Zero hyperparameters. No neural network. One code path.

Module map (paper section ↔ file):

- `_constants`  — numerical fudge factors and feature-flag toggles
- `_frequency`  — calendar periods and frequency-string resolution
- `_stack`      — arithmetic on stacks of series (the pipeline's only form)
- `_period`     — MDL period selection (BIC on the SVD spectrum) among the
                  calendar periods, the strongest periodogram peak and P = 1
- `_shape`      — Shape₁ (frozen K-period average) and Shape₂ (BIC-gated)
- `_level`      — Box-Cox, Ridge with LOOCV soft-average + LWCP, damped trend
- `_forecast`   — the pipeline: `forecast_many()`, `forecast()` and the `FLAIR` class

Example:
    >>> from flaircast import forecast
    >>> samples = forecast(y, horizon=24, freq='H')
    >>> point = samples.mean(axis=0)

    >>> from flaircast import forecast_many
    >>> outs = forecast_many([y1, y2], horizon=24, freq='H')

    >>> from flaircast import FLAIR
    >>> model = FLAIR(freq='H')
    >>> samples = model.predict(y, horizon=24)
"""

from __future__ import annotations

__version__ = "0.8.0"
__all__ = ["FLAIR", "FREQ_TO_PERIOD", "FREQ_TO_PERIODS", "forecast", "forecast_many"]

# Public API.
from ._forecast import FLAIR, forecast, forecast_many
from ._frequency import FREQ_TO_PERIOD, FREQ_TO_PERIODS

# Private helpers re-exported at the package root for tests and external
# callers that import them from `flaircast` directly.  All but the
# frequency helpers take stacks of series (see `_stack`).  The redundant
# `as <name>` aliases are PEP 484 explicit re-exports — they tell ruff
# (and mypy) that these imports are intentional and not dead code.
from ._frequency import _get_period as _get_period
from ._frequency import _get_periods as _get_periods
from ._frequency import _resolve_freq as _resolve_freq
from ._level import _bc as _bc
from ._level import _bc_inv as _bc_inv
from ._level import _bc_lambda as _bc_lambda
from ._level import _estimate_phi as _estimate_phi
from ._level import _ridge_sa as _ridge_sa
from ._period import _select_period as _select_period
from ._shape import _compute_cross_periods as _compute_cross_periods
from ._shape import _compute_shape2 as _compute_shape2
from ._shape import _estimate_shape as _estimate_shape

# Backward compatibility alias.
flair_forecast = forecast
