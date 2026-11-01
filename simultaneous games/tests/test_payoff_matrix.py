import numpy as np
import pytest

from algorithms.backward_induction import BackwardInduction
from goofspiel.game import Goofspiel
from goofspiel.payoff_matrix import MatrixGameSolver, build_payoff_matrix, solve_matrix_game


def test_matching_pennies():
    sol = solve_matrix_game(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    assert sol.value == pytest.approx(0.0, abs=1e-9)
    assert sol.row_strategy == pytest.approx([0.5, 0.5])
    assert sol.col_strategy == pytest.approx([0.5, 0.5])


def test_rock_paper_scissors():
    m = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
    sol = solve_matrix_game(m)
    assert sol.value == pytest.approx(0.0, abs=1e-9)
    assert sol.row_strategy == pytest.approx([1 / 3] * 3)


def test_saddle_point():
    m = np.array([[3.0, 5.0], [2.0, 4.0]])
    sol = solve_matrix_game(m)
    assert sol.value == pytest.approx(3.0)
    assert sol.row_strategy.argmax() == 0 and sol.col_strategy.argmax() == 0


def test_mixed_2x2_value():
    sol = solve_matrix_game(np.array([[2.0, 0.0], [0.0, 1.0]]))
    assert sol.value == pytest.approx(2 / 3)


def test_strategies_guarantee_value():
    rng = np.random.default_rng(1)
    for _ in range(20):
        m = rng.integers(-4, 5, size=(4, 5)).astype(float)
        sol = solve_matrix_game(m)
        assert (sol.row_strategy @ m).min() >= sol.value - 1e-7
        assert (m @ sol.col_strategy).max() <= sol.value + 1e-7


def test_negated_transpose_flips_value():
    rng = np.random.default_rng(2)
    m = rng.integers(-3, 4, size=(3, 4)).astype(float)
    assert solve_matrix_game(m).value == pytest.approx(-solve_matrix_game(-m.T).value)


def test_degenerate_shapes():
    assert solve_matrix_game(np.array([[3.0, 1.0, 2.0]])).value == 1.0
    assert solve_matrix_game(np.array([[3.0], [1.0], [2.0]])).value == 3.0


def test_row_dominance_lp():
    lo = np.array([[3.0, 3.0], [1.0, 5.0], [1.0, 1.0]])
    hi = lo.copy()
    solver = MatrixGameSolver()
    others = np.array([0, 1])
    cols = np.array([0, 1])
    assert solver.row_dominated(lo, hi, 2, others, cols)
    assert not solver.row_dominated(lo, hi, 0, np.array([1, 2]), cols)


def test_col_dominance_lp():
    lo = np.array([[1.0, 5.0, 4.0], [2.0, 6.0, 1.0]])
    hi = lo.copy()
    solver = MatrixGameSolver()
    assert solver.col_dominated(lo, hi, 1, np.array([0, 2]), np.array([0, 1]))


def test_goofspiel_payoff_matrix_shape_and_last_round():
    g = Goofspiel(3)
    s = g.step(g.initial_state(), 1, 1)
    s = g.step(s, 2, 2)
    rows, cols, m = build_payoff_matrix(g, s, lambda child: 0.0)
    assert m.shape == (1, 1)
    assert m[0, 0] == 0.0


def test_payoff_matrix_matches_backward_induction_value():
    g = Goofspiel(3)
    bi = BackwardInduction(g, use_cache=True)
    bi.solve()
    rows, cols, m = build_payoff_matrix(g, g.initial_state(), lambda child: bi.cache.get((child.hand1, child.hand2, g.n - child.round_index), 0.0))
    assert solve_matrix_game(m).value == pytest.approx(bi.solve().value)
    assert m.shape == (3, 3)
