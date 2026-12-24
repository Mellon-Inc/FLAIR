# Changelog

## Unreleased

Forecasts differ from 0.8.0 for the same input and seed: the Level equation and Shape₂ changed.

- **Level equation without a trend**: the Ridge now fits `ΔL_t = a − δ L_{t−1} + γ (L_{t−s} − L_{t−1})`, with `s` the cross-period lag. The regressor in time and its damping factor are gone, and `δ, γ ≥ 0`, `δ/2 + γ ≤ 1` keep the recursion from exploding: the weights of the two lags sum to at most one in absolute value.
- **Shape₂ from measured noise**: the secondary season is the average deviation of its past cycles, shrunk to flat by the noise those cycles show. This replaces the first-harmonic prior, its BIC gate and the fixed weight `nc₂ / (nc₂ + cp)`.
- **Exogenous variables in error-correction form**: each column now enters the Level equation by its change from the period before and its previous value, `θ Δx_t + φ x_{t−1}`. In 0.8.0 it entered by its value alone, next to the regressor in time. On simulated series the error with an informative variable is lower than in 0.8.0 whether the Level wanders or returns to its mean. On Bike Sharing daily the change in MASE is −9.9% over 12 origins (−8.9% in 0.8.0), but 0.0% over 117 origins (−5.1% in 0.8.0). The Ridge guard counts two features per column.
- **Calendar periods from one rule**: the tables `FREQ_TO_PERIOD` and `FREQ_TO_PERIODS` are removed, also from the public API. The candidates are now the two shortest of the minute, hour, day, week and year that span at least 4 observations. For `10S`, `5T`, `10T`, `15T`, `30T`, `H`, `D`, `W`, `M`, `Q` and `A` they are the same as before, so the forecasts are too. Other frequencies change:
  - Multiples now count their own steps. `2H` was folded by 24 observations, which is two days, and is now folded by 12. The same goes for `4H`, `6H`, `20T`, `2D`, `2W` and `3M`.
  - `S` and `T` get a second candidate, 3600 and 1440. No benchmark here has these frequencies, so the effect is not measured.
  - Strings with an unknown unit get no calendar period. They used to match on their last letters, so business hours (`BH`) were folded by 24.
- **A lag that comes out negative is dropped and the Ridge solved again**: `δ` and `γ` were cut at zero one by one, which left the other coefficients at the values fitted next to them. A Level that oscillates out of step with the season then got `δ = 2`, and its forecast alternated far outside the series.
- **Cycles that do not fit into the folded period**: one period is folded and the Level carries its multiples, so a 60-hour cycle on top of a daily one fitted nowhere. The periodogram search now runs again on what the fold leaves, with the same test, and the cycles it accepts are taken out as phase means and added back to the forecast. Series with exogenous variables skip this step. No tuning constant is added. On simulated series (24 hours plus a sinusoid of 17, 30, 36, 60, 100 or 150 hours, noise of standard deviation 1) the MAE goes from 3.2–19.3 to 0.8–0.9, where the noise alone gives 0.8. Such cycles are rare in the benchmarks: 22 of 27,841 sampled GIFT-Eval windows. `forecast_many` takes about 15% longer.
- With these two changes relMASE / relCRPS on GIFT-Eval (97 configs, official evaluation code) go from 0.8131 / 0.5753 to 0.8116 / 0.5731 (95% interval of the ratio 0.996 to 1.001 for MASE and 0.983 to 1.010 for CRPS), and relMASE / relWQL on the 27 Chronos zero-shot datasets from 0.8432 / 0.7025 to 0.8320 / 0.6741. Nearly all of it comes from the first change, and about half of the gain in WQL is on `monash_covid_deaths`. The largest loss is on `bizitobs_service/10S/medium` (MASE +7%, CRPS +56%). Series with fewer than 10 cycles that grow smoothly and exponentially are forecast worse than before, because their growth now continues at its average rate and not at its latest one. The next point gives the figures before these two changes.
- Series of three points use the same Level equation and bounds as longer ones.
- On GIFT-Eval (97 configs, official evaluation code) relMASE / relCRPS go from 0.8295 / 0.5829 to 0.8131 / 0.5753. MASE is lower in 64 configurations and higher in 33 (95% interval of the ratio 0.968 to 0.993), CRPS in 58 and 39 (0.967 to 1.003). On the 27 Chronos zero-shot datasets relMASE / relWQL go from 0.8441 / 0.7069 to 0.8432 / 0.7025. The largest losses in CRPS are on daily and weekly electricity (about +20%), where a few large customers are forecast too low.
- The benchmark tables in the README are those of 0.8.0.

## 0.8.0 (2026-12-23)

Forecasts change only for series where a period outside the calendar table is found. For all others they are identical to 0.7.0 for the same input and seed.

- **Periods outside the calendar table**: the strongest peak of the periodogram, taken relative to a fitted AR(1) spectrum, is now a candidate period for each series. Its position between the frequency bins is read in closed form from the peak and its two neighbours, so long cycles are found exactly too. The candidate pays `2 log(M) / T` in the BIC for the search over `M` frequencies, and its Shape alone must be worth its cost on the detrended series. No tuning constant is added. On GIFT-Eval (official evaluation) the period changes in 215 of 371,330 windows, and relMASE / relCRPS go from 0.8298 / 0.5829 to 0.8295 / 0.5829. The gain is on the series that have such a cycle: 23 hours in M4 Hourly (13 series, median MASE 1.54 → 0.12) and 11 months in M4 Monthly (32 series, 2.37 → 0.36). The 27 Chronos datasets are unchanged at 0.844 / 0.707. (#26, #27)
- **Speed**: the search adds about 10% to `forecast_many` (78 s against 70 s for 0.7.0 on the 190,674 series of the 27 Chronos zero-shot datasets, one thread, same machine).
- Docs: README and README_ja rewritten around the new period selection, with a section and a figure on periods outside the calendar and a list of the cycles the search can miss. The benchmark figures and tables are updated.

## 0.7.0 (2026-12-22)

Forecasts differ from 0.6.1 for the same input and seed: the Shape window, the location shift, period selection and the lower clip all changed.

- **`forecast_many`**: forecasts many series in one call, with per-series seeds and exogenous variables. `out[i]` equals `forecast(ys[i], ...)` with the same seed. The 190,674 series of the 27 Chronos zero-shot datasets take 82 s on one thread, against 842 s for one `forecast` call per series before batching. The gain is largest for many short series and small for a few long ones. (#22, #24, #25)
- **One pipeline**: `forecast` is now `forecast_many` on a single series. The private helpers re-exported from `flaircast` (except the frequency helpers) take stacks of series. (#24)
- Infinite values in `y`, `X_hist` or `X_future` raise `ValueError`. (#24)
- **Shape window from the variogram**: the frozen Shape averages the last K periods, and K is now chosen per series instead of being fixed at 2. With `D_h` the variogram of the per-period proportions, K is the smallest minimiser of `B(K) = (1/K) Σ_{k≤K} D_k − (1/K²) Σ_{d<K} (K−d) D_d`, the expected error of a K-period average against the next period. No noise or drift model is estimated. K is capped at 50; with fewer than 3 periods it stays at 2. (#16)
- **Centred phase noise**: phase-noise residuals are centred per phase, replacing the James-Stein per-phase bias shrinkage of 0.6.0. The phase means it kept pulled every forecast toward a 50-period average Shape, which cancelled the choice of K. (#16)
- **Data-driven location shift**: the shift that makes the series positive was `max(1 − min(y), 1)`, a constant in data units, so the fit depended on the units the data were recorded in. It is now chosen from `max(c · std(y) − min(y), 0)`, `c ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10}`, as the candidate with the smallest rank-1 residual of the period-folded matrix (`max(0.1 · std(y) − min(y), 0)` when P = 1). A multiplicative series keeps a shift near zero, an additive seasonal pattern gets a large one, and the shift for `a · y` is `a` times the shift for `y`. All candidates are scored from one Gram matrix. The period is selected on the unshifted series. (#19, #20)
- **Period selection by BIC per observation**: candidates are scored on a standardised window and compared by BIC / T, so the selected period no longer depends on the units of the series or on how many rows a candidate covers. In 0.6.1, multiplying an hourly series by 100 could move the selected period from 24 to 168. (#14, #18)
- **Lower clip at the physical floor**: non-negative series are clipped at 0 instead of at their observed minimum, so a declining series can be forecast below its past minimum. Series with negative values are clipped at `min(recent min − recent range, global min)`. (#17)
- **Faster Box-Cox λ**: profile likelihood on a 41-point grid with a bounded refinement replaces `scipy.stats.boxcox` (same λ within 1.2e-5 on 2,000 random series). Together with the other changes, `forecast()` takes about 2–5 ms per series instead of 11–16 ms (single thread, series of 120 to 20,000 points). (#14)
- Benchmarks re-measured with this version. GIFT-Eval (97 configs, official evaluation code): relMASE 0.838 → 0.830, relCRPS 0.587 → 0.583. Chronos Benchmark II is now reported on all 27 zero-shot datasets, scored as in the Chronos evaluation script: Agg. Rel. MASE 0.844, Rel. WQL 0.707. This replaces the 25-dataset figures of earlier READMEs.
- Long-term forecasting table re-measured with the new `examples/longterm_reproduction.py` on the standard train / validation / test splits (about 200 evenly spaced test windows per horizon, 50 variables for ECL and Traffic, median of 200 sample paths). The table of earlier READMEs scored the ETT datasets on a test region that ran to the end of each file and Traffic on a different set of 50 variables, so its values are not comparable with the new ones. FLAIR has the lowest MSE on Weather and is second on ECL and Traffic; the earlier table listed FLAIR first on four datasets.
- **Packaging**: `datasets` and `matplotlib` are no longer install requirements. The package imports neither; the runtime dependencies are `numpy` and `scipy`. The example notebooks install `pandas` and `matplotlib` themselves.
- Docs: README "How It Works", benchmark tables and figures brought in line with the current pipeline; README_ja re-synced with the English README; exogenous-variable validation re-run (Bike Sharing daily −8.9%, Jena Climate hourly −18.7%). README figures and links use absolute URLs so they work on the PyPI project page. The tagline reads "One Ridge": period selection and the location shift each run decompositions of their own, so "One SVD" was no longer literal. The line-count claim is dropped, and internal docstrings that described older behaviour are updated.
- Fix: `examples/gift_eval_reproduction.py` fetches the Seasonal Naive baseline from gift-eval's renamed `results/Seasonal_Naive/`. (#21)
- Refactor: remove the unused `_preprocess_y`. (#19)

## 0.6.1 (2026-05-12)

- Repository transferred from `TakatoHonda/FLAIR` to `Mellon-Inc/FLAIR`. Old URLs continue to redirect; PyPI Project URLs and README links updated to the new canonical location.
- Docs: add arXiv badge and BibTeX entry for the companion paper (arXiv:2605.07222).
- Fix: silence mypy `no-any-return` errors triggered by newer numpy stubs (type-comment-only change, no runtime impact).

## 0.6.0 (2026-04-15)

- **Unified BIC with P=1 null model**: period selection now evaluates a P=1 null (mean + noise, 1 parameter) alongside all periodic candidates under a single BIC formula. Periodicity is rejected when the rank-1 fit does not justify the extra Shape parameters. GIFT-Eval relMASE 0.857 → 0.838, relCRPS 0.610 → 0.587.
- **Gavish-Donoho optimal Frobenius shrinkage**: the rank-1 Level is denoised by the minimax-optimal shrinker (Corollary 1, Gavish-Donoho 2014 / SIAM 2017 eq. 3.2), reusing the SVD that BIC already computes. Zero additional matrix decompositions.
- **Dynamic Ridge DoF guard**: LOOCV leverage bound `n_train >= 2p` prevents unstable fits on short series, where `p` is the number of Ridge features including exogenous columns.
- **Horizon-adaptive phase-noise deflation**: phase noise is scaled by `1/sqrt(1+h_test)` to avoid double-counting variance with the LWCP-widened Level paths.
- **James-Stein per-phase bias shrinkage**: removes noise-dominated per-phase offsets in the SVD residual matrix via posterior-mean shrinkage toward zero.
- **Empirical bootstrap for Level noise**: LOOCV residuals are resampled with replacement (preserving empirical skew/kurtosis) instead of parametric Student-t when the residual pool has >= 4 observations.
- **Frozen Shape** (Dirichlet-Multinomial removal): Shape estimation simplified to the global K-period average. The Dirichlet context-conditioning path was removed after the 97-config ablation showed it was marginally harmful.
- Fix: pandas 2.2+ frequency aliases (ME, QE, YE, MS, QS, AS) and anchored forms (QE-DEC) now resolve correctly.
- Fix: add 30-minute period table entry (P=48 daily, 336 weekly).
- Fix: bootstrap variance uses `Var(loo_resid)` instead of `E[r^2]` for mean-subtracted unit residuals.
- Fix: `_bc_inv` overflow guard for `lam > 0` (clips base before exponentiation).
- Fix: lower clip uses physical floor (`y_floor`) only; symmetric range clip removed to preserve lower-quantile calibration.
- Refactor: `_select_period` returns SVD singular values + nc for downstream OptShrink reuse.
- Refactor: switch BIC SVD from `numpy.linalg.svd` to `scipy.linalg.svdvals` (840x faster on fat matrices).
- Refactor: decompose `forecast()` into 14 paper-aligned helper functions across submodules.

## 0.5.0 (2026-04-11)

- **Exogenous variable support**: `forecast()` and `FLAIR.predict()` now accept `X_hist` / `X_future` parameters. Standardized exog columns are appended directly to the Level Ridge feature matrix; the LOOCV soft-averaged Ridge handles regularization, so no separate gating step is required ("One Ridge" preserved). When `X_hist=None` the result is bit-identical to the previous behavior.
- **Empirical validation** in `validation/`: rolling-origin MASE on UCI Bike Sharing daily (−9.4%, 9/12 origins win) and Jena Climate hourly (−15.5%, 19/24 origins win), plus a noise-control showing graceful degradation (mean +0.9%).
- New tests: `tests/test_exogenous.py` adds 21 cases covering smoke, validation, backward compatibility (byte-identity), and effect (informative shifts forecast, noise drift bounded).
- Remove unused module-level `_DIAG` dict (no readers; cleanup only).

## 0.4.1 (2026-04-08)

- Fix: restore historical-range clipping for forecast samples — inverse Box-Cox combined with recursive Student-t simulation can produce extreme values that blow up MASE on certain configs; clip to `[y_lo − range, y_hi + range]` based on a recent-history window, applied after the post-hoc shrinkage.
- Fix: post-hoc interval shrinkage to correct Student-t overdispersion (`sqrt((ν−2)/ν)` toward the median). Validated MASE-safe on GIFT-Eval before re-applying.
- Sync `pyproject.toml` version with `flaircast.__version__`.

## 0.4.0 (2026-04-08)

- **LWCP (Leverage-Weighted Conformal Prediction)**: LOO residuals are now LWCP-normalized (`e_i^LOO / sqrt(1 + h_ii)`) and the test-point interval is scaled by `sqrt(1 + h_test)` per horizon, computed from the same Ridge SVD. Removes leverage-dependent heteroscedasticity in the predictive distribution.
- **Student-t predictive distribution in Box-Cox space**: when σ² is unknown and estimated from LOO residuals, the predictive distribution in BC space is Student-t with `ν = n_train − p`, not Gaussian. As `n → ∞`, `t_ν → N(0,1)`; for short series, the heavier tails reflect higher uncertainty automatically — zero new hyperparameters.
- **Scenario-coherent phase noise** restored as the default: SVD residual columns are sampled in whole columns rather than independently per phase, preserving cross-phase correlation within each forecast block.
- **NaN interpolation** replaces silent 0-fill (`np.interp` for both interior and boundary NaNs); 0-fill biased the Shape and Level estimates downward.
- Refactor: remove the Shape^γ damping experiment ("restore One SVD") — the additional knob did not survive ablation and conflicted with the "One SVD, One Ridge" design philosophy.

## 0.3.0 (2026-04-07)

- LSR1 diff-target reparameterization: Level を random walk として再定式化し、Ridge が差分 ΔL を直接予測
- Damped trend: Level 外挿時に exponential damping を適用し、長期予測の発散を抑制
- GIFT-Eval relMASE 0.885 → 0.857 (-3.2%), relCRPS 0.610 (97 configs, 23 datasets)

## 0.2.1 (2026-04-05)

- Predictive calibration of LOO residuals via leverage correction sqrt(1-h_ii)
- Change Shape K from 5 to 2 (sensitivity analysis shows <0.2% impact for K=2..50)
- Fix pandas offset-anchored frequency resolution (W-SUN to W, Q-DEC to Q)
- Change license from MIT to Apache 2.0

## 0.2.0 (2026-04-02)

- Add `seed` parameter to `forecast()` and `FLAIR` for reproducible results
- Add type hints to all functions (PEP 561 `py.typed` marker)
- Add input validation with `TypeError` / `ValueError` messages
- Add 128 tests (unit, integration, edge case, property-based, golden snapshot), 92% coverage
- Add GitHub Actions CI (Python 3.9-3.13, ruff, mypy)
- Add automated PyPI publish on GitHub release
- Add Colab quick start notebook
- Replace magic numbers with named constants
- Refactor `forecast()` into smaller functions

## 0.1.0 (2026-03-22)

- Initial release
- `forecast()` functional API and `FLAIR` class API
- Level x Shape decomposition with Dirichlet-Multinomial Shape estimation
- MDL period selection via BIC on SVD spectrum
- Shape2 deseasonalization with MDL-gated prior shrinkage
- Ridge regression with GCV soft-average (25 alphas, single SVD)
- Stochastic Level paths with LOO residual noise injection
- Phase noise from SVD Residual Quantiles
