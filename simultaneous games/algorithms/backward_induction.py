from __future__ import annotations

import time

import numpy as np

from algorithms.common import SearchResult, SearchStats
from goofspiel.game import Goofspiel
from goofspiel.payoff_matrix import MatrixGameSolver, MatrixSolution
from goofspiel.state import GoofspielState


class BackwardInduction:
    def __init__(
        self,
        game: Goofspiel,
        use_cache: bool = True,
        depth: int | None = None,
        collect: bool = False,
        name: str | None = None,
    ) -> None:
        self.game = game
        self.use_cache = use_cache
        self.depth = game.n if depth is None else min(depth, game.n)
        self.collect = collect
        self.name = name or ("exhaustive_cached" if use_cache else "exhaustive_nocache")
        self.solver = MatrixGameSolver()
        self.stats = SearchStats()
        self.cache: dict[tuple[int, int, int], float] = {}
        self.records: dict[tuple[int, int, int], tuple] = {}
        self.root_matrix: np.ndarray | None = None

    def _value(self, state: GoofspielState, depth: int) -> float:
        st = self.stats
        st.visited_states += 1
        game = self.game
        if game.is_terminal(state) or depth <= 0:
            st.leaf_nodes += 1
            return 0.0
        key = (state.hand1, state.hand2, depth)
        if self.use_cache:
            st.tt_probes += 1
            hit = self.cache.get(key)
            if hit is not None:
                st.tt_hits += 1
                return hit
        st.expanded_nodes += 1
        rows = game.legal_actions(state, 1)
        cols = game.legal_actions(state, 2)
        matrix = np.empty((len(rows), len(cols)))
        for i, a in enumerate(rows):
            for j, b in enumerate(cols):
                child = game.step(state, a, b)
                matrix[i, j] = game.round_delta(state, a, b) + self._value(child, depth - 1)
        st.entries_total += matrix.size
        st.entries_evaluated += matrix.size
        if self.collect:
            solution = self.solver.solve(matrix)
            self.records[key] = (state, rows, cols, matrix, solution)
            value = solution.value
        else:
            value = self.solver.value(matrix)
        if self.use_cache:
            self.cache[key] = value
            st.tt_stores += 1
        if state.round_index == 0:
            self.root_matrix = matrix
        return value

    def solve(self) -> SearchResult:
        start = time.perf_counter()
        root = self.game.initial_state()
        value = self._value(root, self.depth)
        total = time.perf_counter() - start
        st = self.stats
        st.total_time = total
        st.solver_calls = self.solver.solver_calls
        st.solver_lp_calls = self.solver.solver_lp_calls
        st.matrix_time = self.solver.matrix_time
        cards1 = self.game.legal_actions(root, 1)
        cards2 = self.game.legal_actions(root, 2)
        x = y = None
        if self.root_matrix is not None:
            sol: MatrixSolution = MatrixGameSolver().solve(self.root_matrix)
            x, y = sol.row_strategy, sol.col_strategy
        return SearchResult(
            algorithm=self.name,
            n=self.game.n,
            depth=self.depth,
            exact=self.depth >= self.game.n,
            exact_for_simultaneous=self.depth >= self.game.n,
            value=value,
            stats=st,
            root_cards1=cards1,
            root_cards2=cards2,
            root_strategy1=x,
            root_strategy2=y,
        )
