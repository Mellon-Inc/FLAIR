"""K* chooses how many recent cycles the frozen Shape averages."""

import numpy as np

from flaircast._shape import _k_star, _shape_noise_drift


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


def test_stationary_shape_uses_every_cycle():
    mat = _folded(v_e=1e-4, v_d=0.0, n=40)
    assert _k_star(mat, 40) >= 20


def test_drifting_shape_without_noise_uses_one_cycle():
    mat = _folded(v_e=0.0, v_d=1e-4, n=40)
    assert _k_star(mat, 40) == 1


def test_recovers_variance_ratio():
    # 3 v_e / v_d = 48  ->  K* = sqrt(48.5) ~ 7
    v_e, v_d = _shape_noise_drift(_folded(v_e=1.6e-5, v_d=1e-6, n=500, seed=1))
    assert 4 <= np.sqrt(3 * v_e / v_d + 0.5) <= 10


def test_short_series_keeps_default():
    mat = _folded(v_e=1e-4, v_d=1e-4, n=2)
    assert _k_star(mat, 2) == 2


def test_window_is_capped_at_phase_noise_window():
    from flaircast._constants import _PHASE_NOISE_K

    mat = _folded(v_e=1e-4, v_d=0.0, n=200)
    assert _k_star(mat, 200) <= _PHASE_NOISE_K
