# FLAIR

[![arXiv](https://img.shields.io/badge/arXiv-2605.07222-b31b1b.svg)](https://arxiv.org/abs/2605.07222)
[![PyPI](https://img.shields.io/pypi/v/flaircast)](https://pypi.org/project/flaircast/)
[![Python](https://img.shields.io/pypi/pyversions/flaircast)](https://pypi.org/project/flaircast/)
<a href="https://pepy.tech/projects/flaircast"><img src="https://static.pepy.tech/personalized-badge/flaircast?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=RED&left_text=downloads" alt="PyPI Downloads"></a>
[![CI](https://github.com/Mellon-Inc/FLAIR/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/FLAIR/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/Mellon-Inc/FLAIR)](https://github.com/Mellon-Inc/FLAIR/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/FLAIR/blob/main/examples/quickstart.ipynb)

[日本語版はこちら](https://github.com/Mellon-Inc/FLAIR/blob/main/README_ja.md)

**Factored Level And Interleaved Ridge**: a single-equation time series forecasting method.

Zero hyperparameters. One Ridge. CPU only.

> **Paper:** *Don't Learn the Shape: Forecasting Periodic Time Series by Rank-1 Decomposition* — Takato Honda, 2026.
> [arXiv:2605.07222](https://arxiv.org/abs/2605.07222) · [PDF](https://arxiv.org/pdf/2605.07222) · If you use FLAIR in your research, please [cite the paper](#citation).

- **[Chronos Benchmark II](https://github.com/amazon-science/chronos-forecasting)** (27 zero-shot datasets): Agg. Rel. MASE **0.844**, Rel. WQL **0.707** with no pretraining. Level with Chronos-Bolt-Tiny on MASE (0.845); ahead of AutoTheta (0.859), AutoARIMA (0.869) and AutoETS (0.943)
- **Ahead of PatchTST on [GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval)** (97 configs, 23 datasets): relMASE **0.829** (PatchTST 0.849), relCRPS **0.583** (PatchTST 0.587)
- **Finds cycles the calendar does not know**, such as a 23-hour cycle in hourly data or an 11-month cycle in monthly data. On the 13 of 414 M4 Hourly series where it finds P=23, the median MASE falls from 1.54 to **0.12** ([example](#periods-outside-the-calendar))
- **Pure NumPy/SciPy**. No deep learning, no foundation models, no GPU.

## Table of Contents

- [Pipeline](#pipeline)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Supported Frequencies](#supported-frequencies)
- [Periods Outside the Calendar](#periods-outside-the-calendar)
- [How It Works](#how-it-works)
- [Benchmark Results](#benchmark-results)
- [API Reference](#api-reference)
- [Design Principles](#design-principles)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## Pipeline

FLAIR picks the primary period of a time series, from the calendar or from the data itself, folds the series by it, and separates *what happens* (level) from *how it happens* (shape):

```
y(phase, period) = Level(period) × Shape(phase)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Mellon-Inc/FLAIR/main/assets/fig_pipeline.png" alt="FLAIR Pipeline" width="100%">
</p>

Shape is structural (not learned), so it does not overfit. Level is a smooth, compressed series (one value per period instead of P values) forecast by Ridge regression. Two compressions happen simultaneously: summing P phases into one Level value reduces noise by ~√P, and forecasting Level requires only ⌈H/P⌉ recursive steps instead of H.

## Quick Start

```python
import numpy as np
from flaircast import forecast, forecast_many, FLAIR

y = np.random.rand(500) * 100  # your time series

# ── Functional API ───────────────────────────
samples = forecast(y, horizon=24, freq='H')
point   = samples.mean(axis=0)           # (24,)
lo, hi  = np.percentile(samples, [10, 90], axis=0)

# ── Many series in one call (much faster than a loop) ─
ys   = [np.random.rand(500) * 100 for _ in range(1000)]
outs = forecast_many(ys, horizon=24, freq='H')  # list of (200, 24)

# ── Class API ────────────────────────────────
model   = FLAIR(freq='H')
samples = model.predict(y, horizon=24)

# ── With exogenous variables (weather, prices, holidays, ...) ─
X_hist   = np.column_stack([temperature, humidity, is_holiday])  # (n, 3)
X_future = np.column_stack([temp_fcst,   hum_fcst,   hol_fcst])  # (24, 3)
samples  = forecast(y, horizon=24, freq='H',
                    X_hist=X_hist, X_future=X_future)

# ── From pandas ──────────────────────────────
import pandas as pd
ts = pd.read_csv('data.csv')['value']
samples = forecast(ts.values, horizon=12, freq='M')
```

## Installation

```bash
pip install flaircast
```

Or install from source:

```bash
git clone https://github.com/Mellon-Inc/FLAIR.git
cd FLAIR
pip install .
```

## Supported Frequencies

`freq` is a pandas-style string: a unit (`S`, `T` / `min`, `H` / `h`, `D`, `W`, `M`, `Q`, `A` / `Y`), with or without a count (`5T`, `2H`). The newer aliases (`ME`, `QS`, `YE`) and anchors (`W-SUN`) work too.

The calendar candidates follow from one rule: of the minute, hour, day, week and year, take the two shortest cycles that span at least 4 observations. Hourly data gets 24 and 168 (a day and a week), 15-minute data 4 and 96 (an hour and a day), daily data 7 and 365, monthly data 12, and annual data none. Business days (`B`) and unknown strings get no calendar candidate.

BIC on the SVD spectrum selects the period that best supports a rank-1 structure. Candidates are compared by BIC per observation, so the choice does not depend on the units of the series. A P=1 null model (mean + noise) competes with every periodic candidate under the same BIC, so FLAIR rejects periodicity when the rank-1 fit does not justify the extra Shape parameters.

## Periods Outside the Calendar

`freq` gives the cycles a clock or a calendar imposes. Other cycles, such as the cycle of a machine or a 23-hour cycle in hourly data, are searched for in each series. There is nothing to set: call `forecast` as usual.

<p align="center">
  <img src="https://raw.githubusercontent.com/Mellon-Inc/FLAIR/main/assets/fig_period.png" alt="An M4 Hourly series folded by 24 and by 23 hours, and its forecasts" width="100%">
</p>

The series above is from M4 Hourly. Folded by 24 hours its pattern drifts from one row to the next; folded by 23 hours it lines up. With calendar periods only (flaircast 0.7.0) FLAIR finds no period in it; now it finds P=23.

1. **Nominate**: the strongest peak of the periodogram, relative to the AR(1) spectrum fitted to the series, adds one candidate. Its position between the frequency bins is computed from the peak and its two neighbours, so a long cycle is read correctly too. The peak has to exceed the level that noise reaches over all the frequencies searched. A period that divides a calendar candidate, is a multiple of one, or is too close to one to be told apart is treated as the calendar cycle and dropped
2. **Charge for the search**: the candidate competes with the calendar periods and P=1 under the same BIC, plus `2 log(M) / T` for having been picked among M frequencies
3. **Ask the Shape to pay**: a short period can score well only because its Level follows the series closely. So the repeating pattern alone, on the detrended series, has to be worth its cost

There is no threshold to tune. One period is folded, and the Level carries the calendar periods it divides. A cycle that is neither, such as 60 hours on top of a daily pattern, fits into no fold. The same search and the same test therefore run again on what the fold leaves. The cycles they accept are subtracted from the series and added back to the forecast. On simulated hourly series (8 weeks, a daily cycle plus a 60-hour one, noise of standard deviation 1) this takes the MAE from 10.4 to 0.9, where the noise alone gives 0.8. Series with exogenous variables skip this step, because a cycle there may be the effect of a variable.

Most benchmark series follow the calendar, so the search rarely changes a forecast. On GIFT-Eval it changes the period in 215 of 371,330 windows, and relMASE goes from 0.8298 to 0.8295. The gain is on the series that do have such a cycle:

| Dataset | Period found | Series | Median MASE, 0.7.0 → 0.8.0 |
|---------|:------------:|:------:|:--------------------------:|
| M4 Hourly | 23 hours | 13 of 414 | 1.54 → **0.12** |
| M4 Monthly | 11 months | 32 of 48,000 | 2.37 → **0.36** |

The M4 Monthly row leaves out 13 more series where P=11 is found but the history is too short to use it, so the forecast does not change. Over all 215 windows, the forecast gets better in 65, worse in 56 and stays the same in 94; the median error change is −81% where it gets better and +21% where it gets worse.

## How It Works

1. **MDL Period Selection**: BIC per observation on the SVD spectrum selects the primary period P. The candidates are the calendar periods of the frequency, one period found in the data, and a P=1 null model (mean + noise) that tests whether periodicity exists at all. The period found in the data is the strongest peak of the periodogram relative to a fitted AR(1) spectrum. It pays an extra `2 log(M) / T` for the search over M frequencies, and its Shape alone must be worth its cost ([details](#periods-outside-the-calendar))
2. **Location shift**: the series is shifted by `max(c × std − min, 0)`, with `c` chosen from a fixed grid (0.01 to 10) as the value that brings the period-folded matrix closest to rank one. A multiplicative series keeps a shift near zero; an additive seasonal pattern gets a large one. The shift scales with the data, so it does not depend on units
3. **Reshape** the series into a (P × n_complete) matrix. Dynamic DoF guard (n_train >= 2p + 2) ensures the Ridge fit is stable
4. **Shape** = frozen average of within-period proportions over the last K periods. K is read from the variogram of the proportions, `D_h = mean ‖p_c − p_{c−h}‖²`: it is the smallest minimiser of `B(K) = (1/K) Σ_{k≤K} D_k − (1/K²) Σ_{d<K} (K−d) D_d`, the expected error of a K-period average against the next period. A stable Shape gets a long window, a drifting Shape a short one (K ≤ 50; K = 2 with fewer than 3 periods)
5. **Level** = period totals, denoised by Gavish-Donoho 2014 optimal Frobenius shrinkage (reuses the singular values from the shift selection, no extra matrix decomposition)
6. **Shape₂** = secondary periodic pattern in Level (a calendar period that is a multiple of P, such as 168 for P=24), estimated as `1 + w × r̄`, where `r̄` is the average deviation of its past cycles and `w = max(0, 1 − noise / ‖r̄‖²)` shrinks it by the noise those cycles show. A pattern that repeats is kept, one that does not is dropped. Level is deseasonalized by dividing by Shape₂
7. **Ridge** on deseasonalized Level: Box-Cox → prior-centered reparameterization (random-walk prior) → `ΔL_t = a − δ L_{t−1} + γ (L_{t−s} − L_{t−1})` with δ, γ ≥ 0 and δ/2 + γ ≤ 1, so the weights of the two lags sum to at most one in absolute value and the recursion cannot explode → LOOCV soft-average. There is no regressor in time
8. **Stochastic Level paths**: bootstrap of LOOCV residuals, scaled by LWCP leverages per horizon step
9. **Phase noise**: scenario-coherent column sampling from the rank-1 residual matrix. Residuals are centred per phase, so the noise carries spread only and does not move the frozen Shape, and they are deflated with the horizon. Combined with Level paths: `sample = Level_path × Shape × (1 + phase_noise)`
10. **Support**: samples are clipped to `[floor, recent max + recent range]`. The floor is 0 for a non-negative series, so a declining series can go below its past minimum; a series with negative values gets the lower of its global minimum and `recent min − recent range`

## Benchmark Results

### Chronos Benchmark II (27 zero-shot datasets)

Evaluated as the [Chronos](https://github.com/amazon-science/chronos-forecasting) authors score the zero-shot benchmark (Ansari et al., 2024): the datasets, horizons and metrics of their `zero-shot.yaml`, with `n_samples=200`. Agg. Relative Score = geometric mean of (method / Seasonal Naive) per dataset. Lower is better.

<p align="center">
  <img src="https://raw.githubusercontent.com/Mellon-Inc/FLAIR/main/assets/fig_chronos.png" alt="Chronos Benchmark" width="85%">
</p>

| Model | Params | Agg. Rel. MASE | Agg. Rel. WQL | Pretrained |
|-------|--------|:--------------:|:-------------:|:----------:|
| Chronos-Bolt-Base | 205M | 0.791 | 0.624 | Yes |
| Chronos-T5-Base | 200M | 0.816 | 0.642 | Yes |
| Chronos-Bolt-Small | 48M | 0.819 | 0.636 | Yes |
| Chronos-T5-Large | 710M | 0.821 | 0.650 | Yes |
| Chronos-Bolt-Mini | 21M | 0.822 | 0.644 | Yes |
| Chronos-T5-Small | 46M | 0.830 | 0.665 | Yes |
| Chronos-T5-Mini | 20M | 0.841 | 0.689 | Yes |
| **FLAIR** | **0 HP** | **0.844** | **0.707** | **No** |
| Chronos-Bolt-Tiny | 9M | 0.845 | 0.668 | Yes |
| AutoTheta | — | 0.859 | 0.793 | No |
| AutoARIMA | — | 0.869 | 0.741 | No |
| Chronos-T5-Tiny | 8M | 0.870 | 0.711 | Yes |
| AutoETS | — | 0.943 | 0.814 | No |
| Seasonal Naive | — | 1.000 | 1.000 | No |

Chronos and Seasonal Naive results are the files published in [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) (`scripts/evaluation/results`). AutoARIMA, AutoETS and AutoTheta are the results published in [autogluon/fev](https://github.com/autogluon/fev) (`benchmarks/chronos_zeroshot`). Without any pretraining, FLAIR sits between Chronos-T5-Mini and Chronos-Bolt-Tiny on MASE; on WQL every pretrained model except Chronos-T5-Tiny is ahead.

### GIFT-Eval (97 configs, 23 datasets)

[GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval). 7 domains, short/medium/long horizons. The FLAIR row is measured with the official evaluation code (see `examples/gift_eval_reproduction.py`):

<p align="center">
  <img src="https://raw.githubusercontent.com/Mellon-Inc/FLAIR/main/assets/fig_benchmark.png" alt="GIFT-Eval Benchmark" width="100%">
</p>

| Model | Type | relMASE | relCRPS | Params | GPU |
|-------|------|:-------:|:-------:|:------:|:---:|
| Chronos-Bolt-Base | Foundation | 0.808 | 0.574 | 205M | Yes |
| **FLAIR** | **Statistical** | **0.829** | **0.583** | **0 HP** | **No** |
| PatchTST | Deep Learning | 0.849 | 0.587 | ~1M | Yes |
| Chronos-Large | Foundation | 0.870 | 0.647 | 710M | Yes |
| Moirai-Large | Foundation | 0.875 | 0.599 | 311M | Yes |
| Chronos-Small | Foundation | 0.892 | 0.663 | 46M | Yes |
| iTransformer | Deep Learning | 0.893 | 0.620 | ~5M | Yes |
| TFT | Deep Learning | 0.915 | 0.605 | ~10M | Yes |
| N-BEATS | Deep Learning | 0.938 | 0.816 | ~10M | Yes |
| Seasonal Naive | Baseline | 1.000 | 1.000 | 0 | No |
| DLinear | Deep Learning | 1.061 | 0.846 | ~0.1M | Yes |
| AutoARIMA | Statistical | 1.074 | 0.912 | ~5 | No |
| TimesFM | Foundation | 1.077 | 0.680 | 200M | Yes |
| AutoTheta | Statistical | 1.090 | 1.244 | ~5 | No |
| DeepAR | Deep Learning | 1.343 | 0.853 | ~10M | Yes |
| Prophet | Statistical | 1.540 | 1.061 | ~20 | No |

### Long-term Forecasting (8 datasets)

The long-term benchmark used by PatchTST, iTransformer, DLinear and Autoformer. Every variable is forecast on its own, MSE is computed on series standardised with training-split statistics, and the horizons are {96, 192, 336, 720}.

The FLAIR column is measured with `examples/longterm_reproduction.py` on the usual train / validation / test splits. FLAIR has no look-back parameter, so each forecast uses the whole series before the forecast window, and the point forecast is the median of 200 sample paths. To keep the CPU run short (under 10 minutes on 4 cores), about 200 evenly spaced test windows are scored per horizon, and ECL and Traffic are scored on 50 evenly spaced variables; scoring every test window on ETTh1, ETTh2 and Exchange gives the same averages to three decimals. The other columns are the look-back-96 results listed in the iTransformer paper (Liu et al., ICLR 2024), which score every test window and every variable, so the comparison is indicative.

Average MSE across all 4 horizons:

| Dataset | FLAIR | iTransformer | PatchTST | DLinear | GPU needed |
|---------|:-----:|:------------:|:--------:|:-------:|:----------:|
| **Weather** | **0.239** | 0.258 | 0.259 | 0.265 | **No** |
| ECL | 0.198 | **0.178** | 0.205 | 0.212 | Yes |
| ETTh1 | 0.466 | **0.454** | 0.469 | 0.456 | Yes |
| ETTh2 | 0.394 | **0.383** | 0.387 | 0.559 | Yes |
| ETTm1 | 0.438 | 0.407 | **0.387** | 0.403 | Yes |
| ETTm2 | 0.306 | 0.288 | **0.281** | 0.350 | Yes |
| Exchange | 0.500 | 0.360 | 0.366 | **0.354** | Yes |
| Traffic | 0.449 | **0.428** | 0.481 | 0.625 | Yes |

FLAIR has the lowest MSE on **Weather** and is second, between iTransformer and PatchTST, on ECL and Traffic. On the four ETT datasets it trails the best model by 0.01 to 0.05, and on Exchange, a non-periodic series, by 0.15.

### Why does FLAIR work?

Three compressions act simultaneously:

1. **Noise reduction**: summing P phases into one Level value reduces noise by ~√P
2. **Horizon compression**: forecasting Level requires only ⌈H/P⌉ steps instead of H, reducing error accumulation
3. **Shape is frozen**: Shape is a structural average, not a learned parameter, so it does not overfit

## API Reference

### `forecast(y, horizon, freq, n_samples=200, seed=None, X_hist=None, X_future=None)`

Generate probabilistic forecasts for a univariate time series.

| Parameter | Type | Description |
|-----------|------|-------------|
| `y` | array-like (n,) | Historical observations |
| `horizon` | int | Number of steps to forecast |
| `freq` | str | Frequency string (see [Supported Frequencies](#supported-frequencies)) |
| `n_samples` | int | Number of sample paths (default: 200) |
| `seed` | int or None | Random seed for reproducibility (default: None) |
| `X_hist` | array-like (n, k) or (n,) or None | Historical exogenous variables aligned with `y`. Must be provided together with `X_future`. |
| `X_future` | array-like (horizon, k) or (horizon,) or None | Future exogenous values for the forecast horizon. Must be provided together with `X_hist`. |

**Returns**: `ndarray` of shape `(n_samples, horizon)`. Probabilistic forecast sample paths.

```python
from flaircast import forecast
samples = forecast(y, horizon=24, freq='H')
point   = samples.mean(axis=0)
median  = np.median(samples, axis=0)
lo, hi  = np.percentile(samples, [10, 90], axis=0)

# With exogenous variables
samples = forecast(y, horizon=24, freq='H',
                   X_hist=X_hist, X_future=X_future)
```

When `X_hist=None` (the default) the result is bit-identical to a call without the exog arguments.

### `forecast_many(ys, horizon, freq, n_samples=200, seeds=None, X_hist=None, X_future=None)`

Forecast many series in one call. The series are forecast independently: `out[i]` is what `forecast` returns for `ys[i]` with `seeds[i]`, whichever other series are in the call.

| Parameter | Type | Description |
|-----------|------|-------------|
| `ys` | sequence of array-like | The series; lengths may differ |
| `horizon`, `freq`, `n_samples` | | As in `forecast`, shared by all series |
| `seeds` | sequence of int or None, int or None | One seed per series, or one value used for every series |
| `X_hist`, `X_future` | sequence or None | Exogenous variables as in `forecast`, one entry per series (`None` for a series without). Must be provided together |

**Returns**: list of `ndarray`, each of shape `(n_samples, horizon)`.

```python
from flaircast import forecast_many
out = forecast_many([y1, y2, y3], horizon=24, freq='H', seeds=[0, 1, 2])
out[0].shape   # (200, 24)
```

Use it whenever you have many series. On the 190,674 series of the 27 Chronos zero-shot datasets (one thread, 200 sample paths), `forecast_many` takes 78 s and calling `forecast` once per series takes 678 s. The gain is largest for many short series (17× on M4 Yearly) and small for a few long ones (1.4× on ERCOT). A single series is not faster this way.

### `FLAIR(freq, n_samples=200, seed=None)`

Class wrapper that keeps the frequency, sample count and seed. It forecasts one series per call; for many series use `forecast_many`.

| Method | Description |
|--------|-------------|
| `predict(y, horizon, n_samples=None, seed=None, X_hist=None, X_future=None)` | Same as `forecast()`, uses instance defaults |

```python
from flaircast import FLAIR
model = FLAIR(freq='D', n_samples=500)
for series, X_h, X_f in dataset:
    samples = model.predict(series, horizon=7, X_hist=X_h, X_future=X_f)
```

### Exogenous variables

FLAIR accepts an arbitrary number of per-step exogenous columns. The columns are aggregated to the per-period (Level) timescale via period mean, z-scored using training-window statistics, and appended to the Level Ridge by their change from the period before and their previous value, `θ Δx_t + φ x_{t−1}`: the error-correction form of a regression of the Level on them. **No new hyperparameters, no model selection** — the existing LOOCV soft-averaged Ridge inside `_ridge_sa` handles regularization, so noise covariates are naturally damped without any explicit gating step. "One Ridge" is preserved.

- **Recommended setup**: at least a few dozen complete periods of training data (e.g. 60–90 days for daily exog, 60+ days for hourly exog) for stable coefficient estimates.
- **Validated improvements**: see `validation/` for rolling-origin benchmarks. UCI Bike Sharing daily: MASE −9.9% over 12 origins (8 win), but no change over 117 origins. Jena Climate hourly: MASE −18.7% (20/24 origins win), measured with 0.8.0.
- **Graceful degradation**: passing pure-noise exog raises MASE by 1 to 3% on average (+1.8% with three noise columns and +3.1% with seven on Bike Sharing, 117 origins).
- **Limitation**: exog is coupled to the Level (per-period) factor only. Intra-period variation in `X` (e.g. hourly temperature within a daily period) is collapsed by the period mean and is not captured.

End-to-end walkthrough on the UCI Bike Sharing dataset: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/FLAIR/blob/main/examples/exogenous_variables.ipynb)

## Design Principles

FLAIR applies the **Minimum Description Length** principle at every scale:

| Scale | Mechanism | MDL Role |
|-------|-----------|----------|
| Period P | BIC per observation on SVD spectrum + P=1 null; a period found by FFT also pays for the search | Select simplest rank-1 structure or reject periodicity |
| Location shift | Smallest rank-1 residual over a std-relative grid | Choose between a multiplicative and an additive reading |
| Rank-1 σ₁ | Gavish-Donoho shrinkage | Minimax-optimal denoising of the leading singular value |
| Shape | Frozen K-period average, K from the variogram | Structural (not learned), cannot overfit |
| Shape₂ | Shrinkage by the measured noise | Kept only as far as its cycles agree |
| Ridge α | LOOCV soft-average | Select model complexity via cross-validation |
| DoF guard | n_train >= 2p + 2 | Ensures LOOCV leverage stability, with a margin of two cycles |

## Limitations

- **Non-periodic series**: the Level × Shape decomposition provides no compression benefit when there is no periodicity (e.g., exchange rates). Use a dedicated non-periodic model instead
- **Intermittent demand**: series with >30% zeros are poorly served by the multiplicative structure. Croston-type methods are better suited
- **Coarse exogenous resolution**: `X_hist` / `X_future` are aggregated to the per-period (Level) timescale via period mean. Intra-period variation in covariates (e.g. hourly weather within a daily period) is dropped by design
- **Short series**: with fewer than 7 complete periods (four more for each exogenous column) the series is not folded, and the Ridge runs on the raw series (P=1). The leverage of so few periods would make the intervals unreliable
- **Period search**: periods are searched for in whole steps, so a cycle of 23.5 steps is not represented exactly. It can also miss a cycle in these cases:
  - Cycles that repeat fewer than 7 times in the history. As the folded period they are found but not used (see Short series). Next to a folded period, 3 repeats are enough
  - Cycles close to a calendar period. In the M4 Hourly series above, telling 23 hours from 24 took 12 days of data
  - Multiples of a calendar period, such as 14 days in daily data, which are not searched for
  - Patterns whose strongest peak is a harmonic

## Citation

If you use FLAIR in your research, please cite:

```bibtex
@misc{honda2026flair,
  title         = {Don't Learn the Shape: Forecasting Periodic Time Series by Rank-1 Decomposition},
  author        = {Honda, Takato},
  year          = {2026},
  eprint        = {2605.07222},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2605.07222},
  url           = {https://arxiv.org/abs/2605.07222}
}
```

## License

Apache License 2.0
