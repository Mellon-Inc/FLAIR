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
from typing import Any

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

# ``_fminbound`` updates this many problems or more as arrays, fewer one by one.
# Speed only: both take the same path to the same numbers.
_BRENT_MIN_STACK = 16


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


# State of a bounded search, ten numbers per problem in SciPy's names: the
# bracket a, b; the points fulc, nfc, xf; the last two steps rat, e; and the
# values fx, ffulc, fnfc at xf, fulc, nfc.  The three functions below take the
# numbers as floats (one problem) or as arrays (many): ``where`` is the
# matching choice, `_where_float` or ``np.where``, and all other operations are
# the same IEEE arithmetic in both, so a problem takes the same path either way.
_SQRT_EPS = math.sqrt(2.2e-16)
_GOLDEN = 0.5 * (3.0 - math.sqrt(5.0))


def _where_float(cond: Any, x: Any, y: Any) -> Any:
    return x if cond else y


def _brent_active(st: Any, third: float) -> Any:
    """Whether the search has not converged."""
    a, b, xf = st[0], st[1], st[4]
    return abs(xf - 0.5 * (a + b)) > 2.0 * (_SQRT_EPS * abs(xf) + third) - 0.5 * (b - a)


def _brent_propose(st: Any, third: float, where: Callable[..., Any]) -> tuple[Any, Any, Any]:
    """Next point ``x`` to evaluate, and the steps ``rat``, ``e`` that lead to it."""
    a, b, fulc, nfc, xf, rat, e, fx, ffulc, fnfc = st
    xm = 0.5 * (a + b)
    tol1 = _SQRT_EPS * abs(xf) + third
    tol2 = 2.0 * tol1
    # Parabola through the last three points.
    r = (xf - nfc) * (fx - ffulc)
    q = (xf - fulc) * (fx - fnfc)
    p = (xf - fulc) * q - (xf - nfc) * r
    q = 2.0 * (q - r)
    p = where(q > 0.0, -p, p)
    q = abs(q)
    accept = (
        (abs(e) > tol1) & (abs(p) < abs(0.5 * q * e)) & (p > q * (a - xf)) & (p < q * (b - xf))
    )
    rat_p = (p + 0.0) / where(accept, q, 1.0)
    x_p = xf + rat_p
    near = ((x_p - a) < tol2) | ((b - x_p) < tol2)
    rat_p = where(near, where(xm >= xf, tol1, -tol1), rat_p)
    # Golden section where the parabola is not accepted.
    e_g = where(xf >= xm, a - xf, b - xf)
    e_new = where(accept, rat, e_g)
    rat_new = where(accept, rat_p, _GOLDEN * e_g)
    step = where(abs(rat_new) > tol1, abs(rat_new), tol1)
    return xf + where(rat_new >= 0.0, step, -step), rat_new, e_new


def _brent_update(st: Any, x: Any, fu: Any, rat: Any, e: Any, where: Callable[..., Any]) -> Any:
    """State after the objective at ``x`` came out as ``fu``."""
    a, b, fulc, nfc, xf, _, _, fx, ffulc, fnfc = st
    best = fu <= fx
    right = x >= xf
    second = (fu <= fnfc) | (nfc == xf)
    third = (fu <= ffulc) | (fulc == xf) | (fulc == nfc)
    return (
        where(best, where(right, xf, a), where(right, a, x)),
        where(best, where(right, b, xf), where(right, x, b)),
        where(best | second, nfc, where(third, x, fulc)),
        where(best, xf, where(second, x, nfc)),
        where(best, x, xf),
        rat,
        e,
        where(best, fu, fx),
        where(best | second, fnfc, where(third, fu, ffulc)),
        where(best, fx, where(second, fu, fnfc)),
    )


def _fminbound(
    f: Callable[[Float, Index | slice], Float],
    x1: Float,
    x2: Float,
    xatol: float = 1e-5,
    maxfun: int = 500,
) -> tuple[Float, Float, Index]:
    """SciPy's bounded scalar minimiser (Brent), run on many problems at once.

    Follows ``scipy.optimize`` ``_minimize_scalar_bounded`` step for step,
    so each row visits the points the scalar routine would visit.
    ``f(x, rows)`` evaluates the objective of the given rows together.  The
    arithmetic between evaluations runs on arrays, or on Python floats when
    so few rows are left that NumPy's cost per call would exceed the
    arithmetic (``_BRENT_MIN_STACK``).
    Returns ``(x, f(x), flag)``; a non-zero flag marks a row that did not
    converge.
    """
    nrow = len(x1)
    third = xatol / 3.0
    x0 = x1 + _GOLDEN * (x2 - x1)
    zero = np.zeros(nrow)
    flag = np.zeros(nrow, dtype=np.intp)
    num = 1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        fx0 = f(x0, slice(None))
        st = np.array([x1, x2, x0, x0, x0, zero, zero, fx0, fx0, fx0])
        rows = np.flatnonzero(_brent_active(st, third))
        while len(rows) and num < maxfun:
            sub = st[:, rows]
            if len(rows) >= _BRENT_MIN_STACK:
                x, rat, e = _brent_propose(sub, third, np.where)
                sub = np.array(_brent_update(sub, x, f(x, rows), rat, e, np.where))
                active = _brent_active(sub, third)
            else:
                each = sub.T.tolist()
                steps = [_brent_propose(s, third, _where_float) for s in each]
                fu = f(np.array([step[0] for step in steps]), rows).tolist()
                each = [
                    _brent_update(s, x, y, rat, e, _where_float)
                    for s, (x, rat, e), y in zip(each, steps, fu)
                ]
                sub = np.array(each).T
                active = np.array([_brent_active(s, third) for s in each])
            st[:, rows] = sub
            rows = rows[active]
            num += 1
    flag[rows] = 1
    flag[np.isnan(st[4]) | np.isnan(st[7])] = 2
    return st[4], st[7], flag
