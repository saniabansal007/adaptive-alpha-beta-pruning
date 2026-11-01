from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import linprog

from config import TOL
from goofspiel.game import Goofspiel
from goofspiel.state import GoofspielState


@dataclass(frozen=True)
class MatrixSolution:
    value: float
    row_strategy: np.ndarray
    col_strategy: np.ndarray


class MatrixGameSolver:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.solver_calls = 0
        self.solver_lp_calls = 0
        self.dominance_lp_calls = 0
        self.matrix_time = 0.0
        self.dominance_time = 0.0

    def value(self, matrix: np.ndarray) -> float:
        start = time.perf_counter()
        self.solver_calls += 1
        result = self._value(matrix)
        self.matrix_time += time.perf_counter() - start
        return result

    def solve(self, matrix: np.ndarray) -> MatrixSolution:
        start = time.perf_counter()
        self.solver_calls += 1
        result = self._solve(matrix)
        self.matrix_time += time.perf_counter() - start
        return result

    def _value(self, matrix: np.ndarray) -> float:
        m, n = matrix.shape
        if m == 1:
            return float(matrix.min())
        if n == 1:
            return float(matrix.max())
        lower = float(matrix.min(axis=1).max())
        upper = float(matrix.max(axis=0).min())
        if upper - lower <= TOL:
            return lower
        return self._lp(matrix).value

    def _solve(self, matrix: np.ndarray) -> MatrixSolution:
        m, n = matrix.shape
        row_mins = matrix.min(axis=1)
        col_maxs = matrix.max(axis=0)
        lower = float(row_mins.max())
        upper = float(col_maxs.min())
        if m == 1 or n == 1 or upper - lower <= TOL:
            x = np.zeros(m)
            y = np.zeros(n)
            x[int(row_mins.argmax())] = 1.0
            y[int(col_maxs.argmin())] = 1.0
            return MatrixSolution(lower if m > 1 and n > 1 else float(matrix.min() if m == 1 else matrix.max()), x, y)
        return self._lp(matrix)

    def _lp(self, matrix: np.ndarray) -> MatrixSolution:
        m, n = matrix.shape
        shift = float(matrix.min())
        shifted = matrix - shift + 1.0
        self.solver_lp_calls += 1
        res = linprog(
            np.ones(m),
            A_ub=-shifted.T,
            b_ub=-np.ones(n),
            bounds=(0, None),
            method="highs",
        )
        if res.status != 0:
            raise RuntimeError(f"matrix game LP failed: {res.message}")
        total = float(res.x.sum())
        value = 1.0 / total + shift - 1.0
        x = res.x / total
        w = -np.asarray(res.ineqlin.marginals)
        y = w / w.sum()
        return MatrixSolution(value, x, y)

    def row_dominated(self, lo: np.ndarray, hi: np.ndarray, i: int, others: np.ndarray, cols: np.ndarray) -> bool:
        start = time.perf_counter()
        self.dominance_lp_calls += 1
        k = len(others)
        a = lo[np.ix_(others, cols)]
        target = hi[i, cols]
        res = linprog(
            np.zeros(k),
            A_ub=-a.T,
            b_ub=-target,
            A_eq=np.ones((1, k)),
            b_eq=[1.0],
            bounds=(0, None),
            method="highs",
        )
        self.dominance_time += time.perf_counter() - start
        return res.status == 0

    def col_dominated(self, lo: np.ndarray, hi: np.ndarray, j: int, others: np.ndarray, rows: np.ndarray) -> bool:
        start = time.perf_counter()
        self.dominance_lp_calls += 1
        k = len(others)
        a = hi[np.ix_(rows, others)]
        target = lo[rows, j]
        res = linprog(
            np.zeros(k),
            A_ub=a,
            b_ub=target,
            A_eq=np.ones((1, k)),
            b_eq=[1.0],
            bounds=(0, None),
            method="highs",
        )
        self.dominance_time += time.perf_counter() - start
        return res.status == 0


def solve_matrix_game(matrix: np.ndarray) -> MatrixSolution:
    return MatrixGameSolver().solve(np.asarray(matrix, dtype=float))


def build_payoff_matrix(
    game: Goofspiel,
    state: GoofspielState,
    child_value: Callable[[GoofspielState], float],
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray]:
    rows = game.legal_actions(state, 1)
    cols = game.legal_actions(state, 2)
    matrix = np.empty((len(rows), len(cols)))
    for i, a in enumerate(rows):
        for j, b in enumerate(cols):
            child = game.step(state, a, b)
            matrix[i, j] = game.round_delta(state, a, b) + child_value(child)
    return rows, cols, matrix
