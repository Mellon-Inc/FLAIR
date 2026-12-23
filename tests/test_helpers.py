"""Unit tests for flaircast private helper functions.

The pipeline's operators take stacks of series; the tests pass stacks of one.
"""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from flaircast import (
    _bc,
    _bc_inv,
    _bc_lambda,
    _compute_shape2,
    _get_period,
    _get_periods,
    _resolve_freq,
    _ridge_sa,
)
from flaircast._forecast import _fit, forecast_many
from flaircast._level import _mp_median, _optshrink_factor
from flaircast._stack import _BRENT_MIN_STACK, _POWER_MIN_SIZE, _fminbound, _rank1_residual

# ── _resolve_freq ───────────────────────────────────────────────────────


class TestResolveFreq:
    def test_lowercase_to_uppercase(self):
        assert _resolve_freq("h") == "H"
        assert _resolve_freq("d") == "D"
        assert _resolve_freq("w") == "W"

    def test_min_to_t(self):
        assert _resolve_freq("min") == "T"
        assert _resolve_freq("5min") == "5T"
        assert _resolve_freq("15MIN") == "15T"

    def test_already_normalized(self):
        assert _resolve_freq("H") == "H"
        assert _resolve_freq("5T") == "5T"

    def test_mixed_case(self):
        assert _resolve_freq("Min") == "T"


# ── _get_period ─────────────────────────────────────────────────────────


class TestGetPeriod:
    def test_is_the_shortest_calendar_period(self):
        assert _get_period("15T") == 4
        assert _get_period("30min") == 48
        assert _get_period("W-SUN") == 52

    def test_none_is_1(self):
        assert _get_period("A") == 1

    def test_unknown_returns_1(self):
        assert _get_period("UNKNOWN") == 1

    def test_case_insensitive(self):
        assert _get_period("h") == 24
        assert _get_period("d") == 7


# ── _get_periods ────────────────────────────────────────────────────────


class TestGetPeriods:
    @pytest.mark.parametrize(
        "freq,expected",
        [
            # The candidate lists of 0.8.0, which the rule reproduces.
            ("10S", [6, 360]),
            ("5T", [12, 288]),
            ("10T", [6, 144]),
            ("15T", [4, 96]),
            ("30T", [48, 336]),
            ("H", [24, 168]),
            ("D", [7, 365]),
            ("W", [52]),
            ("M", [12]),
            ("Q", [4]),
            ("A", []),
            ("Y", []),
        ],
    )
    def test_rule_reproduces_the_old_table(self, freq, expected):
        assert _get_periods(freq) == expected

    @pytest.mark.parametrize(
        "freq,expected",
        [
            ("S", [60, 3600]),
            ("T", [60, 1440]),
            ("20T", [72, 504]),
            ("2H", [12, 84]),
            ("4H", [6, 42]),
            ("6H", [4, 28]),
            ("12H", [14, 730]),
            ("2W", [26]),
            ("3M", [4]),
        ],
    )
    def test_multiples_count_their_own_steps(self, freq, expected):
        assert _get_periods(freq) == expected

    @pytest.mark.parametrize("freq", ["BME", "CBMS", "BM"])
    def test_business_month_ends_are_months(self, freq):
        assert _get_periods(freq) == [12]

    @pytest.mark.parametrize("freq", ["UNKNOWN", "B", "", "0H", "1H30T"])
    def test_unknown_returns_empty(self, freq):
        assert _get_periods(freq) == []

    def test_case_insensitive(self):
        assert _get_periods("h") == [24, 168]


# ── _bc_lambda ──────────────────────────────────────────────────────────


class TestBcLambda:
    def test_positive_array_returns_in_range(self):
        rng = np.random.RandomState(42)
        y = rng.exponential(10, 100)
        lam = _bc_lambda(y[None])[0]
        assert 0.0 <= lam <= 1.0

    def test_few_positives_returns_1(self):
        y = np.array([1.0, 2.0, -5.0, -3.0, -1.0])
        assert _bc_lambda(y[None])[0] == 1.0

    def test_all_negative_returns_1(self):
        y = np.array([-5.0, -3.0, -1.0, -10.0])
        assert _bc_lambda(y[None])[0] == 1.0

    def test_constant_positive(self):
        # All identical values may cause scipy to fail -> fallback to 1.0
        y = np.full(100, 5.0)
        lam = _bc_lambda(y[None])[0]
        assert 0.0 <= lam <= 1.0

    def test_does_not_depend_on_the_stack(self):
        rng = np.random.RandomState(0)
        # Powers of a normal: the optimum lies near 1 / power, inside [0, 1].
        size = 3 * _BRENT_MIN_STACK
        y = rng.normal(6.0, 1.0, (size, 60)) ** rng.uniform(1.0, 6.0, (size, 1))
        alone = np.concatenate([_bc_lambda(row[None]) for row in y])
        assert len(np.unique(alone)) > _BRENT_MIN_STACK
        for b in (2, _BRENT_MIN_STACK - 1, _BRENT_MIN_STACK, size):
            np.testing.assert_array_equal(_bc_lambda(y[:b]), alone[:b])

    def test_same_bits_as_scipy_on_the_textbook_likelihood(self):
        # np.var and minimize_scalar, one series at a time.
        def scalar(y):
            logy = np.log(y)
            lc = logy - logy.mean()

            def neg_llf(lam):
                v = np.var(logy)
                if lam > 0.0:
                    v = np.var(np.exp(lam * lc)) * np.exp(2 * lam * logy.mean()) / float(lam) ** 2
                return float(-((lam - 1.0) * logy.sum() - 0.5 * len(y) * np.log(v)))

            grid = np.linspace(0.0, 1.0, 41)
            i = int(np.argmin([neg_llf(lam) for lam in grid]))
            bounds = (grid[max(i - 1, 0)], grid[min(i + 1, 40)])
            res = minimize_scalar(neg_llf, bounds=bounds, method="bounded")
            return res.x if res.fun <= neg_llf(grid[i]) else grid[i]

        rng = np.random.RandomState(1)
        y = rng.normal(6.0, 1.0, (300, 37)) ** rng.uniform(0.8, 8.0, (300, 1))
        np.testing.assert_array_equal(_bc_lambda(y), [scalar(row) for row in y])


# ── _fminbound ──────────────────────────────────────────────────────────


class TestFminbound:
    @pytest.mark.parametrize("size", [1, _BRENT_MIN_STACK - 1, _BRENT_MIN_STACK, 100])
    def test_same_points_as_scipy(self, size):
        # Rows converge after different numbers of steps, so a large stack
        # also crosses from arrays to floats on the way.
        rng = np.random.RandomState(size)
        c, d, w = rng.uniform(-0.2, 1.2, size), rng.uniform(-3, 3, size), rng.uniform(1, 9, size)

        def f(x, c, d, w):
            u = x - c
            return u * u * (1.0 + d * u + w * u * u) + 0.1 * abs(x - 0.5)

        lo, hi = np.zeros(size), rng.uniform(0.5, 1.0, size)
        x, fx, flag = _fminbound(lambda x, rows: f(x, c[rows], d[rows], w[rows]), lo, hi)
        want = [
            minimize_scalar(f, args=(c[i], d[i], w[i]), bounds=(lo[i], hi[i]), method="bounded")
            for i in range(size)
        ]
        np.testing.assert_array_equal(x, [r.x for r in want])
        np.testing.assert_array_equal(fx, [r.fun for r in want])
        assert not flag.any()

    @pytest.mark.parametrize("size", [1, 2 * _BRENT_MIN_STACK])
    def test_flags_rows_that_run_out_of_evaluations(self, size):
        c = np.full(size, 0.3)
        *_, flag = _fminbound(
            lambda x, rows: np.cosh(x - c[rows]), np.zeros(size), np.ones(size), maxfun=4
        )
        assert (flag == 1).all()


# ── _bc / _bc_inv roundtrip ────────────────────────────────────────────


class TestBoxCox:
    @pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_roundtrip(self, lam):
        y = np.array([1.0, 2.0, 5.0, 10.0, 50.0])
        z = _bc(y[None], np.array([lam]))
        y_back = _bc_inv(z[None], np.array([lam]))[0, 0]
        np.testing.assert_allclose(y_back, y, rtol=1e-10)

    def test_bc_clamps_negatives(self):
        y = np.array([-5.0, 0.0, 1.0])
        z = _bc(y[None], np.array([0.5]))
        assert np.all(np.isfinite(z))

    def test_bc_inv_lam_zero_uses_exp(self):
        z = np.array([0.0, 1.0, 2.0])
        result = _bc_inv(z[None, None], np.array([0.0]))[0, 0]
        np.testing.assert_allclose(result, np.exp(z))

    def test_bc_inv_clips_extreme(self):
        z = np.array([100.0, -100.0])
        result = _bc_inv(z[None, None], np.array([0.0]))[0, 0]
        assert np.all(np.isfinite(result))


# ── _ridge_sa ───────────────────────────────────────────────────────────


class TestRidgeSA:
    def test_identity_system(self):
        X = np.eye(5)
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        beta, loo, Vt, s, d_avg = _ridge_sa(X[None], y[None])
        assert beta.shape == (1, 5)
        assert loo.shape == (1, 5)
        assert Vt.shape[1] == s.shape[1] == d_avg.shape[1]

    def test_simple_regression(self):
        rng = np.random.RandomState(42)
        n = 50
        X = np.column_stack([np.ones(n), np.arange(n, dtype=float) / n])
        true_beta = np.array([3.0, 2.0])
        y = X @ true_beta + rng.normal(0, 0.1, n)
        beta, *_ = _ridge_sa(X[None], y[None])
        np.testing.assert_allclose(beta[0], true_beta, atol=0.5)

    def test_loo_residuals_reasonable(self):
        rng = np.random.RandomState(42)
        n = 30
        X = np.column_stack([np.ones(n), rng.randn(n)])
        y = 2 * X[:, 1] + rng.normal(0, 0.5, n)
        _, loo, *_ = _ridge_sa(X[None], y[None])
        assert np.all(np.isfinite(loo))
        # LOO residuals should be in a reasonable range
        assert np.std(loo) < 10 * np.std(y)


# ── _compute_shape2 ────────────────────────────────────────────────────


class TestComputeShape2:
    def test_uniform_level(self):
        L = np.ones((1, 20))
        S2, flat = _compute_shape2(L, cp=7)
        assert not flat[0]
        np.testing.assert_allclose(S2[0], 1.0, atol=1e-5)

    def test_periodic_level(self):
        rng = np.random.RandomState(42)
        # Create Level with clear day-of-week pattern
        cp = 7
        n_complete = 56  # 8 complete secondary periods
        base_pattern = np.array([1.2, 0.8, 1.0, 1.1, 0.9, 1.3, 0.7])
        L = np.tile(base_pattern, 8) + rng.normal(0, 0.05, n_complete)
        S2, flat = _compute_shape2(L[None], cp=cp)
        assert not flat[0]
        np.testing.assert_allclose(S2[0].mean(), 1.0, atol=1e-5)
        assert S2.shape == (1, cp)
        assert np.argmax(S2[0]) == 5 and np.argmin(S2[0]) == 6

    def test_repeating_season_is_kept_whole(self):
        # Identical seasons carry no noise: the average is not shrunk, and
        # position 0 is the first cycle of the history (59 = 8 * 7 + 3).
        season = np.array([1.2, 0.8, 1.0, 1.1, 0.9, 1.3, 0.7])
        L = 50.0 * season[np.arange(59) % 7]
        S2, _ = _compute_shape2(L[None], cp=7)
        np.testing.assert_allclose(S2[0], season, atol=1e-6)

    def test_noise_is_shrunk_to_nearly_flat(self):
        rng = np.random.RandomState(3)
        L = 100.0 + rng.normal(0, 10, (200, 28))
        S2, _ = _compute_shape2(L, cp=7)
        raw = L.reshape(200, 4, 7).mean(axis=1) / L.mean(axis=1)[:, None] - 1
        # Half of the pure-noise series are set exactly flat, and the rest
        # keep a small part of the raw average.
        assert np.mean(np.ptp(S2, axis=1) == 0) > 0.4
        assert np.sum((S2 - 1) ** 2) < 0.25 * np.sum(raw**2)

    def test_growth_is_not_a_season(self):
        L = 100.0 + 2.0 * np.arange(42)
        S2, _ = _compute_shape2(L[None], cp=7)
        np.testing.assert_allclose(S2[0], 1.0, atol=1e-9)

    def test_zero_level_is_flat(self):
        # No proportions can be taken of a zero Level: Shape₂ is 1.
        S2, flat = _compute_shape2(np.zeros((1, 20)), cp=7)
        assert flat[0]
        np.testing.assert_array_equal(S2[0], 1.0)

    def test_one_series_per_row(self):
        rng = np.random.RandomState(0)
        L = 10.0 + rng.rand(3, 30)
        L[1] = 0.0
        S2, flat = _compute_shape2(L, cp=7)
        assert flat.tolist() == [False, True, False]
        for b in (0, 2):
            np.testing.assert_array_equal(S2[b], _compute_shape2(L[b : b + 1], cp=7)[0][0])


# ── Gavish-Donoho shrinkage tests ─────────────────────────────────────


class TestMpMedian:
    def test_returns_positive(self):
        for beta in [0.1, 0.5, 1.0]:
            assert _mp_median(beta) > 0

    def test_cached(self):
        v1 = _mp_median(0.24)
        v2 = _mp_median(0.24)
        assert v1 == v2

    def test_monotone_decreasing(self):
        # MP median decreases as beta increases (toward square matrix)
        m1 = _mp_median(0.1)
        m2 = _mp_median(0.5)
        m3 = _mp_median(1.0)
        assert m1 > m2 > m3


class TestOptShrinkFactor:
    def test_degenerate_returns_one(self):
        assert _optshrink_factor(np.zeros((1, 1)), P=1, n_complete=10)[0] == 1.0
        assert _optshrink_factor(np.zeros((1, 2)), P=2, n_complete=2)[0] == 1.0

    def test_strong_signal_near_one(self):
        # Strong rank-1: sigma_1 >> noise → factor close to 1
        svd_s = np.array([100.0, 1.0, 0.5, 0.3])
        f = _optshrink_factor(svd_s[None], P=4, n_complete=100)[0]
        assert 0.95 < f <= 1.0

    def test_subcritical_returns_one(self):
        # All singular values equal → no spike → factor = 1.0
        svd_s = np.ones(5) * 0.1
        assert _optshrink_factor(svd_s[None], P=5, n_complete=5)[0] == 1.0

    def test_in_zero_one_range(self):
        rng = np.random.RandomState(0)
        mat = rng.randn(12, 50)
        mat += np.outer(rng.randn(12) * 5, np.ones(50))  # add rank-1
        from scipy.linalg import svdvals

        s = svdvals(mat)
        f = _optshrink_factor(s[None], P=12, n_complete=50)[0]
        assert 0 < f <= 1.0


class TestRank1Residual:
    """``tr G − λ₁`` of a stack of Gram matrices."""

    @staticmethod
    def _exact(G):
        return np.trace(G, axis1=1, axis2=2) - np.linalg.eigvalsh(G)[:, -1]

    @staticmethod
    def _grams(kind, q, n=12, seed=0):
        rng = np.random.default_rng(seed)
        if kind == "near_rank_one":  # a positive level times a shape, plus noise
            A = np.outer(rng.gamma(5.0, 1.0, q), 1 + rng.random(3 * q)) + rng.random((n, q, 3 * q))
        elif kind == "spread":  # no eigenvalue stands out
            A = rng.standard_normal((n, q, 3 * q))
        else:  # two leading eigenvalues that nearly tie
            U = np.stack([np.linalg.qr(rng.standard_normal((q, q)))[0] for _ in range(n)])
            lam = np.r_[1.0, 1.0 - 1e-6, np.full(q - 2, 1e-3)]
            return (U * lam) @ U.transpose(0, 2, 1)
        return A @ A.transpose(0, 2, 1)

    @pytest.mark.parametrize("q", [2, 7, _POWER_MIN_SIZE - 1, _POWER_MIN_SIZE, 24, 104])
    @pytest.mark.parametrize("kind", ["near_rank_one", "spread", "near_tie"])
    def test_matches_the_eigendecomposition(self, kind, q):
        G = self._grams(kind, q)
        tr = np.trace(G, axis1=1, axis2=2)
        np.testing.assert_allclose(
            _rank1_residual(G), self._exact(G), rtol=0, atol=1e-13 * tr.max()
        )

    def test_does_not_stop_at_a_smaller_eigenvalue(self):
        # The start vector (the column of the largest diagonal entry) is an
        # exact eigenvector, of the second eigenvalue.
        q = _POWER_MIN_SIZE + 4
        G = np.ones((1, q, q))
        G[0, 0, :] = G[0, :, 0] = 0.0
        G[0, 0, 0] = q / 2
        np.testing.assert_allclose(_rank1_residual(G), [q / 2], rtol=1e-12)

    def test_rank_one_and_zero(self):
        q = _POWER_MIN_SIZE + 8
        u = np.linspace(1.0, 2.0, q)
        G = np.stack([np.outer(u, u), np.zeros((q, q))])
        res = _rank1_residual(G)
        assert res[1] == 0.0
        assert 0.0 <= res[0] <= 1e-13 * np.trace(G[0])

    @pytest.mark.parametrize("q", [7, 40])
    def test_one_matrix_per_row(self, q):
        G = np.concatenate(
            [self._grams(k, q, n=5) for k in ("near_rank_one", "spread", "near_tie")]
        )
        together = _rank1_residual(G)
        for i in range(len(G)):
            assert _rank1_residual(G[i : i + 1])[0] == together[i]


# ── Level equation ────────────────────────────────────────────────────


class TestLevelEquation:
    def test_lag_weights_sum_to_at_most_one(self):
        # In absolute value, so that the recursion cannot explode whatever
        # the history looks like.
        rng = np.random.RandomState(0)
        noise = rng.normal(0, 1, (60, 40 * 7))
        tail = np.vstack([noise[:20], np.cumsum(noise[20:40], axis=1), np.exp(noise[40:])])
        scale, y_min = tail.std(axis=1), tail.min(axis=1)
        fit = _fit(1, (7,), 7, tail, scale, y_min, 50)
        assert fit.max_cp == 7
        lag1, season = fit.beta[:, 1], fit.beta[:, 2]
        assert (season >= 0).all()
        assert (np.abs(lag1) + season <= 1 + 1e-12).all()

    def test_three_points_are_bounded_too(self):
        tail = np.array([[100.0, 101.0, 150.0], [100.0, 90.0, 10.0], [5.0, 5.0, 5.0]])
        fit = _fit(1, (), 1, tail, tail.std(axis=1), tail.min(axis=1), 40)
        assert (np.abs(fit.beta[:, 1]) <= 1 + 1e-12).all()

    def test_alternating_level_is_followed(self):
        # High and low cycles in turn: the forecast alternates around the
        # mean instead of staying at one extreme.
        t = np.arange(50)
        rng = np.random.RandomState(0)
        y = 100 + 20 * (-1.0) ** t + rng.normal(0, 2, (20, 50))
        median = np.median(forecast_many(list(y[:, :40]), 10, "Y", 200, seeds=0), axis=1)
        assert np.abs(median - y[:, 40:]).mean() < 8
