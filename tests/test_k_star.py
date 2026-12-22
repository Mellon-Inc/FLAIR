"""The frozen Shape's window K minimises the variogram error B(K)."""

import numpy as np
import pytest

from flaircast._constants import _PHASE_NOISE_K
from flaircast._shape import _shape_window as _shape_window_stack
from flaircast._shape import _window_from_variogram


def _shape_window(mat: np.ndarray, n: int) -> int:
    """Window of one folded matrix ``(phase, cycle)``, from its first ``n`` cycles."""
    mat = mat[:, :n]
    return int(_shape_window_stack((mat / mat.sum(axis=0))[None])[0])


def _folded(v_e: float, v_d: float, n: int, P: int = 24, seed: int = 0) -> np.ndarray:
    """Columns are proportions s_c + e_c with a random-walk Shape s_c."""
    rng = np.random.default_rng(seed)
    s = np.full(P, 1.0 / P) + 0.3 / P * np.sin(2 * np.pi * np.arange(P) / P)
    cols = []
    for _ in range(n):
        s = s + rng.normal(0.0, np.sqrt(v_d / P), P)
        cols.append(s + rng.normal(0.0, np.sqrt(v_e / P), P))
    mat = np.array(cols).T
    return 100.0 * (mat - mat.min() + 1e-3)  # positive, arbitrary units


@pytest.mark.parametrize("ratio", [0.5, 4.0, 16.0, 48.0, 200.0])
def test_linear_variogram_gives_k_star(ratio: float) -> None:
    # Random-walk Shape: D_h = 2 v_e + h v_d, so B(K) is minimised at
    # K* = sqrt(3 v_e / v_d + 1/2) (up to rounding of a flat minimum).
    v_d = 1.0
    v_e = ratio * v_d
    D = 2 * v_e + np.arange(1, 51) * v_d
    k_star = np.sqrt(3 * v_e / v_d + 0.5)
    assert abs(_window_from_variogram(D[None])[0] - k_star) <= 1.0


def test_b_of_k_matches_backtest_of_k_cycle_mean() -> None:
    # B(K) is the mean squared error of the K-cycle mean against the next
    # cycle; compare the argmin with a brute-force backtest.
    mat = _folded(v_e=2e-5, v_d=1e-6, n=400, seed=3)
    p = mat / mat.sum(axis=0)
    errs = [
        np.mean([np.sum((p[:, c - K : c].mean(axis=1) - p[:, c]) ** 2) for c in range(50, 400)])
        for K in range(1, 51)
    ]
    assert abs(_shape_window(mat[:, :400], 400) - (int(np.argmin(errs)) + 1)) <= 3


def test_stationary_shape_uses_the_longest_window() -> None:
    mat = _folded(v_e=1e-4, v_d=0.0, n=200)
    assert _shape_window(mat, 200) >= _PHASE_NOISE_K - 10


def test_drifting_shape_without_noise_uses_one_cycle() -> None:
    mat = _folded(v_e=0.0, v_d=1e-4, n=40)
    assert _shape_window(mat, 40) == 1


def test_short_series_keeps_default() -> None:
    mat = _folded(v_e=1e-4, v_d=1e-4, n=2)
    assert _shape_window(mat, 2) == 2
