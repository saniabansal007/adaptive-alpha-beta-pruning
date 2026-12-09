"""
plaat.py -- the algorithms advocated by Plaat, Schaeffer, Pijls & de Bruin,
"Best-First Fixed-Depth Game-Tree Search in Practice", IJCAI 1995, rebuilt on
THIS project's checkers engine so they can be compared like-for-like:

  * aspiration_negascout_id : the paper's baseline ("Aspiration NegaScout"):
        iterative deepening + aspiration window + NegaScout + transposition
        table.
  * mtd_f_id                : the paper's headline algorithm MTD(f):
        iterative deepening + a sequence of zero-window MT() calls (memory
        enhanced Test procedure, i.e. alpha-beta with a TT) that converge on
        the minimax value from above and below -- a best-first search that is
        implemented with depth-first alpha-beta passes.

Setup mirrors the paper's: both use a transposition table that stores a LOWER
and an UPPER bound per position (the paper's MT needs both), TT-move first,
otherwise the engine's fixed move-generation order (NO learned ordering), the
same static evaluation and the same iterative-deepening depth as the other
engines in benchmark.py.

Node accounting: every node visited in every pass of the final iteration is
counted (the paper counts all work); `leaves` = static evaluations.
Nothing here touches the existing engines.
"""

import math
import time

from engine import generate_moves, apply_move, evaluate, zobrist_hash
from search import SearchStats

INF = math.inf
TT_MAX = 2_000_000


class BoundsTT:
    """Transposition table holding (depth, lower, upper, best_move)."""

    def __init__(self):
        self.t = {}

    def get(self, key):
        return self.t.get(key)

    def store(self, key, depth, lower, upper, move):
        if len(self.t) >= TT_MAX:
            self.t.clear()
        self.t[key] = (depth, lower, upper, move)


def _tt_first(moves, mv):
    if mv is None or len(moves) < 2:
        return moves
    for i, m in enumerate(moves):
        if m.start == mv.start and m.end == mv.end and m.captured == mv.captured:
            if i:
                moves = moves[:]
                moves.insert(0, moves.pop(i))
            break
    return moves


def _ab_tt(board, player, depth, alpha, beta, st, ply, tt, scout):
    """Alpha-beta (scout=False) or NegaScout (scout=True) with a bounds TT.
    Fail-soft negamax. With alpha = beta-1 this is MT() of the paper."""
    st.nodes_total += 1
    key = zobrist_hash(board, player)
    ent = tt.get(key)
    tt_move = None
    if ent is not None:
        e_depth, lo, up, tt_move = ent
        if e_depth >= depth:
            if lo >= beta:
                return lo
            if up <= alpha:
                return up
            if lo == up:
                return lo
            if lo > alpha:
                alpha = lo
            if up < beta:
                beta = up

    moves = generate_moves(board, player)
    if not moves:
        return -50_000 + ply
    if depth == 0:
        st.leaves += 1
        return evaluate(board) * player

    moves = _tt_first(moves, tt_move)
    a0 = alpha
    best = -INF
    best_move = None
    first = True
    for m in moves:
        child = apply_move(board, m, player)
        if scout and not first and beta - alpha > 1:
            # NegaScout: null-window probe, re-search on fail-high
            v = -_ab_tt(child, -player, depth - 1, -alpha - 1, -alpha, st, ply + 1, tt, scout)
            if alpha < v < beta:
                v = -_ab_tt(child, -player, depth - 1, -beta, -v, st, ply + 1, tt, scout)
        else:
            v = -_ab_tt(child, -player, depth - 1, -beta, -alpha, st, ply + 1, tt, scout)
        first = False
        if v > best:
            best = v
            best_move = m
        if best > alpha:
            alpha = best
        if alpha >= beta:
            st.cutoffs += 1
            break

    # store bounds (reset them if this search is deeper than the stored one)
    if ent is not None and ent[0] == depth:
        lo, up = ent[1], ent[2]
    else:
        lo, up = -INF, INF
    if best <= a0:
        up = best
    elif best >= beta:
        lo = best
    else:
        lo = up = best
    tt.store(key, depth, lo, up, best_move)
    return best


def aspiration_negascout_id(board, player, max_depth, initial_window=30):
    st = SearchStats()
    tt = BoundsTT()
    t0 = time.perf_counter()
    guess = evaluate(board) * player
    score = guess
    for depth in range(1, max_depth + 1):
        window = initial_window
        alpha, beta = guess - window, guess + window
        it_nodes = it_leaves = 0
        while True:
            ds = SearchStats()
            v = _ab_tt(board, player, depth, alpha, beta, ds, 0, tt, True)
            it_nodes += ds.nodes_total
            it_leaves += ds.leaves
            st.cutoffs += ds.cutoffs
            if v <= alpha or v >= beta:
                st.researches += 1
                window *= 2
                if v <= alpha:
                    alpha = v - window
                else:
                    beta = v + window
                if window > 20_000:
                    alpha, beta = -INF, INF
                continue
            score = v
            break
        st.nodes_total += it_nodes
        st.leaves += it_leaves
        st.nodes_by_depth[depth] = it_nodes          # ALL passes of this iteration
        st.leaves_by_depth[depth] = it_leaves
        guess = score
    st.final_depth = max_depth
    st.score = score
    st.elapsed = time.perf_counter() - t0
    return st


def mtd_f_id(board, player, max_depth):
    """MTD(f) with iterative deepening; first guess = previous iteration's value."""
    st = SearchStats()
    tt = BoundsTT()
    t0 = time.perf_counter()
    f = evaluate(board) * player
    for depth in range(1, max_depth + 1):
        g = f
        upper, lower = INF, -INF
        it_nodes = it_leaves = passes = 0
        while lower < upper:
            beta = g + 1 if g == lower else g
            ds = SearchStats()
            g = _ab_tt(board, player, depth, beta - 1, beta, ds, 0, tt, False)
            it_nodes += ds.nodes_total
            it_leaves += ds.leaves
            st.cutoffs += ds.cutoffs
            passes += 1
            if g < beta:
                upper = g
            else:
                lower = g
        f = g
        st.nodes_total += it_nodes
        st.leaves += it_leaves
        st.nodes_by_depth[depth] = it_nodes          # ALL MT passes of this iteration
        st.leaves_by_depth[depth] = it_leaves
        st.researches += passes - 1                  # extra passes beyond the first
    st.final_depth = max_depth
    st.score = f
    st.elapsed = time.perf_counter() - t0
    return st
