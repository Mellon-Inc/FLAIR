"""Arithmetic on stacks of series.

The pipeline is written once, for a stack of series: every array carries the
series on its leading axis, and a single series is a stack of one.  A
forecast costs little arithmetic (the matrices are tiny) and many NumPy
calls, so one call per step for the whole stack is what makes many series
fast.

This module holds what the stacked pipeline needs and NumPy or SciPy offer
only one problem at a time, or not in a form whose rounding is independent
of the stack:

- `_blocks`      — split a stack so that a step's work array stays in the CPU cache
- `_mv`, `_dot`  — matrix-vector and inner products, one BLAS call per series
- `_rank1_residual` — energy of a matrix outside its leading singular triple
- `_fminbound`   — SciPy's bounded scalar minimiser, many problems at once

The result for a series never depends on which other series share its stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Float = NDArray[np.floating]
Index = NDArray[np.intp]
Mask = NDArray[np.bool_]

# Elements of the largest work array of a block.
_BLOCK_ELEMS = 1 << 16

# ``_rank1_residual`` runs power iteration on matrices of at least this size,
# for at most this many steps.  Both trade speed only: the eigendecomposition
# that takes over returns the same number to rounding.  A smaller matrix is
# decomposed in less time than the NumPy calls of a few steps take, and on
# real data the matrices that settle at all do so well within the limit.
_POWER_MIN_SIZE = 16
_POWER_MAX_ITER = 20


def _blocks(n_rows: int, elems_per_row: int, budget: int = _BLOCK_ELEMS) -> list[slice]:
    """Row slices such that a block holds about ``budget`` elements."""
    step = max(1, budget // max(elems_per_row, 1))
    return [slice(i, i + step) for i in range(0, n_rows, step)]


def _mv(A: Float, x: Float) -> Float:
    """Stacked matrix @ vector."""
    return np.matmul(A, x[:, :, None])[:, :, 0]  # type: ignore[no-any-return]


def _dot(a: Float, b: Float) -> Float:
    """Stacked inner product."""
    return np.matmul(a[:, None, :], b[:, :, None])[:, 0, 0]  # type: ignore[no-any-return]


def _pow_scalar(x: Float, y: float) -> Float:
    """``x ** y`` as Python computes it for a float (libm, not the SIMD loop)."""
    return np.array([math.pow(v, y) for v in x.tolist()])


def _rank1_residual(G: Float) -> Float:
    """Energy outside the leading eigenvalue, ``tr G − λ₁``, of each Gram matrix.

    ``G`` is a stack ``(n, q, q)`` of Gram matrices ``A Aᵀ``, so the result
    is the squared distance of ``A`` from the nearest rank-one matrix,
    ``‖A‖_F² − σ₁²``.  Only the largest eigenvalue is needed, and power
    iteration finds it with a guaranteed error: for a unit vector ``v``
    with Rayleigh quotient ``R = vᵀ G v`` and residual ``ε = ‖G v − R v‖``,

        ``R ≤ λ₁ ≤ R + ε² / (2R − tr G)``    whenever ``R > tr G / 2``

    (Temple's inequality; the second eigenvalue of a positive semi-definite
    matrix is at most ``tr G − λ₁ ≤ tr G − R``).  The iteration stops when
    that interval is narrower than the rounding error of ``G`` itself, so no
    tolerance has to be chosen, and it cannot stop at another eigenvalue.

    ``eigvalsh`` solves the matrices too small for the iteration to pay
    (``_POWER_MIN_SIZE``) and those it has not settled in ``_POWER_MAX_ITER``
    steps: no eigenvalue holds half of the trace, or the second one is close
    to the first.
    """
    n, q = G.shape[:2]
    tr = np.trace(G, axis1=1, axis2=2)
    top = np.zeros(n)
    solved = tr <= 0
    if q >= _POWER_MIN_SIZE:
        left = np.flatnonzero(~solved)  # matrices still iterating
        A = G if len(left) == n else G[left]
        t = tr[left]
        # Start from the column with the largest diagonal entry.
        v = A[np.arange(len(left)), :, np.argmax(np.diagonal(A, axis1=1, axis2=2), axis=1)]
        eps = np.finfo(float).eps
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for _ in range(_POWER_MAX_ITER):
                if len(left) == 0:
                    break
                v = v / np.sqrt(_dot(v, v))[:, None]
                w = _mv(A, v)
                R = _dot(v, w)
                r = (w - R[:, None] * v) / t[:, None]  # in units of the trace
                done = _dot(r, r) <= eps * (2.0 * R / t - 1.0)
                if done.any():
                    top[left[done]] = R[done]
                    solved[left[done]] = True
                    keep = ~done
                    left, A, t, w = left[keep], A[keep], t[keep], w[keep]
                v = w
    rest = np.flatnonzero(~solved)
    if len(rest):
        top[rest] = np.linalg.eigvalsh(G if len(rest) == n else G[rest])[:, -1]
    return np.maximum(tr - top, 0.0)  # type: ignore[no-any-return]


def _fminbound(
    f: Callable[[Float, Index | None], Float],
    x1: Float,
    x2: Float,
    xatol: float = 1e-5,
    maxfun: int = 500,
) -> tuple[Float, Float, Index]:
    """SciPy's bounded scalar minimiser (Brent), run on many problems at once.

    Follows ``scipy.optimize`` ``_minimize_scalar_bounded`` step for step,
    so each row visits the points the scalar routine would visit.
    ``f(x, rows)`` evaluates the objective of the given rows (``None``: all).
    Returns ``(x, f(x), flag)``; a non-zero flag marks a row that did not
    converge.
    """
    nrow = len(x1)
    sqrt_eps = math.sqrt(2.2e-16)
    gm = 0.5 * (3.0 - math.sqrt(5.0))
    third = xatol / 3.0
    # State rows: a, b, fulc, nfc, xf, rat, e, fx, ffulc, fnfc.
    st = np.empty((10, nrow))
    st[0], st[1] = x1, x2
    st[2] = st[0] + gm * (st[1] - st[0])
    st[3] = st[4] = st[2]
    st[5] = st[6] = 0.0
    st[7] = st[8] = st[9] = f(st[4].copy(), None)
    fu = np.full(nrow, np.inf)
    num = 1
    flag = np.zeros(nrow, dtype=np.intp)
    tol1 = sqrt_eps * np.abs(st[4]) + third
    act = np.abs(st[4] - 0.5 * (st[0] + st[1])) > (2.0 * tol1 - 0.5 * (st[1] - st[0]))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while True:
            n_act = int(np.count_nonzero(act))
            if n_act == 0:
                break
            full = n_act == nrow
            s = None if full else np.flatnonzero(act)
            a_, b_, fulc_, nfc_, xf_, rat_, e_, fx_, ffulc_, fnfc_ = st if full else st[:, s]
            xm_ = 0.5 * (a_ + b_)
            tol1_ = sqrt_eps * np.abs(xf_) + third
            tol2_ = 2.0 * tol1_

            # Parabolic fit, accepted only where the scalar routine accepts it.
            r = (xf_ - nfc_) * (fx_ - ffulc_)
            q = (xf_ - fulc_) * (fx_ - fnfc_)
            p = (xf_ - fulc_) * q - (xf_ - nfc_) * r
            q = 2.0 * (q - r)
            p = np.where(q > 0.0, -p, p)
            q = np.abs(q)
            accept = (
                (np.abs(e_) > tol1_)
                & (np.abs(p) < np.abs(0.5 * q * e_))
                & (p > q * (a_ - xf_))
                & (p < q * (b_ - xf_))
            )
            rat_p = (p + 0.0) / q
            x_p = xf_ + rat_p
            near = ((x_p - a_) < tol2_) | ((b_ - x_p) < tol2_)
            si = np.sign(xm_ - xf_) + ((xm_ - xf_) == 0)
            rat_p = np.where(near, tol1_ * si, rat_p)
            # Golden-section step everywhere else.
            e_g = np.where(xf_ >= xm_, a_ - xf_, b_ - xf_)
            e_n = np.where(accept, rat_, e_g)
            rat_n = np.where(accept, rat_p, gm * e_g)

            si = np.sign(rat_n) + (rat_n == 0)
            x = xf_ + si * np.maximum(np.abs(rat_n), tol1_)
            fu_ = f(x, s)
            num += 1

            le = fu_ <= fx_
            ge = x >= xf_
            new = np.empty((10, n_act))
            new[0] = np.where(le == ge, np.where(le, xf_, x), a_)
            new[1] = np.where(le == ge, b_, np.where(le, xf_, x))
            c1 = ~le & ((fu_ <= fnfc_) | (nfc_ == xf_))
            c2 = ~le & ~c1 & ((fu_ <= ffulc_) | (fulc_ == xf_) | (fulc_ == nfc_))
            move = le | c1
            new[2] = np.where(move, nfc_, np.where(c2, x, fulc_))
            new[8] = np.where(move, fnfc_, np.where(c2, fu_, ffulc_))
            new[3] = np.where(le, xf_, np.where(c1, x, nfc_))
            new[9] = np.where(le, fx_, np.where(c1, fu_, fnfc_))
            new[4] = np.where(le, x, xf_)
            new[7] = np.where(le, fu_, fx_)
            new[5], new[6] = rat_n, e_n
            tol1_n = sqrt_eps * np.abs(new[4]) + third
            half_n = 0.5 * (new[1] - new[0])
            go = np.abs(new[4] - 0.5 * (new[0] + new[1])) > (2.0 * tol1_n - half_n)
            if full:
                st, fu, act = new, fu_, go
            else:
                st[:, s], fu[s], act[s] = new, fu_, go
            if num >= maxfun:
                flag[act] = 1
                break
    flag[np.isnan(st[4]) | np.isnan(st[7]) | np.isnan(fu)] = 2
    return st[4], st[7], flag
