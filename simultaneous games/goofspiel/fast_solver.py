"""Fast exact solver for the small zero-sum matrix games that appear at Goofspiel nodes.

``scipy.optimize.linprog`` costs ~1.5 ms per call even for 3x3 matrices, which dominates the
runtime of the SMAB family (about 90% at N=6).  ``FastMatrixSolver`` replaces it with

* a tiny dense simplex on the dual LP  max 1.y  s.t.  A y <= 1, y >= 0  (A shifted to be > 0),
  with Dantzig pivoting and a Bland fallback against cycling;
* a certificate check (primal and dual strategies must bracket the value to 1e-9) -- if the
  check fails the solver silently falls back to HiGHS, so results never depend on the fast path;
* dominance tests expressed as matrix-game values (row i is dominated iff the game
  ``lo[others] - hi[i]`` has value >= 0; column j iff ``hi[:, others] - lo[:, j]`` has value <= 0),
  which removes the feasibility LPs entirely;
* memoisation of matrix values (re-searches in MTD-style loops revisit identical matrices).
"""

from __future__ import annotations

import time

import numpy as np

from config import TOL
from goofspiel.payoff_matrix import MatrixGameSolver, MatrixSolution

_EPS = 1e-11
_CERT_TOL = 1e-9
_DOM_TOL = 1e-9


def _simplex_dual(shifted: np.ndarray, max_pivots: int = 400):
    """Solve max sum(y) s.t. shifted @ y <= 1, y >= 0.  Returns (y, x') or None on failure."""
    m, n = shifted.shape
    width = n + m + 1
    tab = np.zeros((m + 1, width))
    tab[:m, :n] = shifted
    tab[:m, n : n + m] = np.eye(m)
    tab[:m, -1] = 1.0
    tab[m, :n] = -1.0
    basis = list(range(n, n + m))
    bland = False
    for it in range(max_pivots):
        if it == 40:
            bland = True
        cost = tab[m, :-1]
        if bland:
            cand = np.flatnonzero(cost < -_EPS)
            if cand.size == 0:
                break
            col = int(cand[0])
        else:
            col = int(cost.argmin())
            if cost[col] >= -_EPS:
                break
        column = tab[:m, col]
        pos = column > _EPS
        if not pos.any():
            return None  # unbounded: cannot happen for a positive matrix
        ratios = np.full(m, np.inf)
        ratios[pos] = tab[:m, -1][pos] / column[pos]
        best = ratios.min()
        ties = np.flatnonzero(ratios <= best + 1e-12)
        if bland and ties.size > 1:
            row = int(min(ties, key=lambda r: basis[r]))
        else:
            row = int(ties[column[ties].argmax()])
        tab[row] /= tab[row, col]
        factor = tab[:, col].copy()
        factor[row] = 0.0
        tab -= np.outer(factor, tab[row])
        basis[row] = col
    else:
        return None
    y = np.zeros(n)
    for r, b in enumerate(basis):
        if b < n:
            y[b] = tab[r, -1]
    x = tab[m, n : n + m].copy()
    return y, x


class FastMatrixSolver(MatrixGameSolver):
    def __init__(self, memo_limit: int = 20000) -> None:
        self._memo: dict[tuple, float] = {}
        self._memo_limit = memo_limit
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self.cache_hits = 0
        self.fallbacks = 0
        self._memo = {}

    # ---- value with memoisation -------------------------------------------------------
    def value(self, matrix: np.ndarray) -> float:
        start = time.perf_counter()
        self.solver_calls += 1
        key = (matrix.shape, matrix.tobytes())
        hit = self._memo.get(key)
        if hit is not None:
            self.cache_hits += 1
            result = hit
        else:
            result = self._value(matrix)
            if len(self._memo) < self._memo_limit:
                self._memo[key] = result
        self.matrix_time += time.perf_counter() - start
        return result

    # ---- LP replacement ---------------------------------------------------------------
    def _lp(self, matrix: np.ndarray) -> MatrixSolution:
        self.solver_lp_calls += 1
        sol = self._fast(matrix)
        if sol is None:
            self.fallbacks += 1
            self.solver_lp_calls -= 1  # the parent counts it again
            return super()._lp(matrix)
        return sol

    def _fast(self, matrix: np.ndarray) -> MatrixSolution | None:
        m, n = matrix.shape
        shift = float(matrix.min())
        shifted = matrix - shift + 1.0
        out = _simplex_dual(shifted)
        if out is None:
            return None
        y, xp = out
        sy, sx = float(y.sum()), float(xp.sum())
        if sy <= 0.0 or sx <= 0.0:
            return None
        x = xp / sx
        yy = y / sy
        lower = float((x @ matrix).min())
        upper = float((matrix @ yy).max())
        if upper - lower > _CERT_TOL * max(1.0, abs(upper), abs(lower)):
            return None
        return MatrixSolution(0.5 * (lower + upper), x, yy)

    # ---- dominance as matrix-game values ------------------------------------------------
    def row_dominated(self, lo, hi, i, others, cols) -> bool:
        start = time.perf_counter()
        a = lo[others][:, cols] - hi[i, cols][None, :]
        if (a.max(axis=0) < -_DOM_TOL).any():
            res = False
        else:
            self.dominance_lp_calls += 1
            res = self._value(a) >= -_DOM_TOL
        self.dominance_time += time.perf_counter() - start
        return res

    def col_dominated(self, lo, hi, j, others, rows) -> bool:
        start = time.perf_counter()
        a = hi[rows][:, others] - lo[rows, j][:, None]
        if (a.min(axis=1) > _DOM_TOL).any():
            res = False
        else:
            self.dominance_lp_calls += 1
            res = self._value(a) <= _DOM_TOL
        self.dominance_time += time.perf_counter() - start
        return res
