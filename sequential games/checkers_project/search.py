"""
search.py — two Alpha-Beta search engines over the checkers engine:

1. standard_negamax_id   : plain deterministic iterative-deepening AB.
                           Fixed move-generation order, full window every
                           iteration, no transposition table.

2. adaptive_negamax_id   : iterative-deepening AB using
                              - LightGBM move ranker -> Softmax confidences
                                for move ordering (adaptive_ordering)
                              - Zobrist-hashed Transposition Table for
                                state reuse across the tree AND across ID
                                iterations
                              - Aspiration windows around the previous
                                iteration's score, with exponential
                                re-search widening on fail-high/fail-low
                              - A history heuristic table that feeds back
                                into the ranker's feature vector

Both return a SearchStats object so the benchmark can compute nodes
searched, effective branching factor, pruning, TT hits and re-searches.
"""

import math
import time
from dataclasses import dataclass, field

from ranker import hist_scores_for
from engine import (
    generate_moves, apply_move, evaluate, game_over, zobrist_hash,
    TranspositionTable, EXACT, LOWER, UPPER,
)

INF = math.inf


@dataclass
class SearchStats:
    nodes_total: int = 0
    nodes_by_depth: dict = field(default_factory=dict)
    cutoffs: int = 0
    tt_hits: int = 0
    tt_probes: int = 0
    researches: int = 0
    elapsed: float = 0.0
    final_depth: int = 0
    score: float = 0.0
    leaves: int = 0                                   # static evaluations (depth-0 nodes)
    leaves_by_depth: dict = field(default_factory=dict)   # leaves of THIS iteration



# 1) Standard deterministic Alpha-Beta

def _negamax_plain(board, player, depth, alpha, beta, stats, ply):
    stats.nodes_total += 1
    stats.nodes_by_depth[ply] = stats.nodes_by_depth.get(ply, 0) + 1

    # OPTIMISATION: legal moves are generated ONCE per node. The original
    # called game_over() (a full move generation) once or twice and then
    # generate_moves() again. Same results, same node counts.
    moves = generate_moves(board, player)   # fixed deterministic order
    if not moves:
        return -50_000 + ply
    if depth == 0:
        stats.leaves += 1
        return evaluate(board) * player

    best = -INF
    for m in moves:
        child = apply_move(board, m, player)
        val = -_negamax_plain(child, -player, depth - 1, -beta, -alpha, stats, ply + 1)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            stats.cutoffs += 1
            break
    return best


def standard_negamax_id(board, player, max_depth):
    stats = SearchStats()
    t0 = time.perf_counter()
    score = 0.0
    for depth in range(1, max_depth + 1):
        depth_stats = SearchStats()
        score = _negamax_plain(board, player, depth, -INF, INF, depth_stats, 0)
        stats.nodes_total += depth_stats.nodes_total
        stats.cutoffs += depth_stats.cutoffs
        stats.nodes_by_depth[depth] = depth_stats.nodes_total  # nodes for THIS iteration
        stats.leaves += depth_stats.leaves
        stats.leaves_by_depth[depth] = depth_stats.leaves
    stats.final_depth = max_depth
    stats.score = score
    stats.elapsed = time.perf_counter() - t0
    return stats



# 2) Adaptive Alpha-Beta: LightGBM ordering + Softmax + Zobrist TT
#    + Aspiration windows with fail-high/fail-low re-search


class HistoryTable(dict):
    """History-heuristic table ((start, end) -> score). Behaves exactly like
    the plain dict used before, but also tracks its running maximum so the
    search no longer has to scan every value (max(history.values())) at
    every node. Values only ever grow, so the tracked max is exact."""

    def __init__(self):
        super().__init__()
        self.max = 1                       # original used 1 for an empty table

    def bump(self, k, inc):
        v = self.get(k, 0) + inc
        self[k] = v
        if v > self.max:
            self.max = v


class BoundsTT:
    """Dual-bound Transposition Table holding (depth, lower, upper, best_move).
    Supports narrowing alpha and beta during probe, which is essential for
    NegaScout and MTD(f)."""

    def __init__(self, max_entries=500_000):
        self.table = {}
        self.max_entries = max_entries
        self.hits = 0
        self.probes = 0
        self.stores = 0

    def probe(self, key, depth, alpha, beta):
        self.probes += 1
        ent = self.table.get(key)
        if ent is None:
            return None, None, alpha, beta
        self.hits += 1
        e_depth, lo, up, tt_move = ent
        if e_depth >= depth:
            if lo >= beta:
                return lo, tt_move, alpha, beta
            if up <= alpha:
                return up, tt_move, alpha, beta
            if lo == up:
                return lo, tt_move, alpha, beta
            if lo > alpha:
                alpha = lo
            if up < beta:
                beta = up
        return None, tt_move, alpha, beta

    def store(self, key, depth, lo, up, move):
        if len(self.table) >= self.max_entries:
            self.table.clear()
        self.table[key] = (depth, lo, up, move)
        self.stores += 1


class _SearchCaches:
    """Per-search caches (created fresh for every adaptive_negamax_id call,
    so nothing leaks between positions)."""
    MAX_ENTRIES = 400_000

    def __init__(self):
        self.moves = {}      # zobrist key -> legal-move list
        self.feats = {}      # (key, start, end, captured) -> (feature row, opp replies)

    def trim(self):
        if len(self.moves) > self.MAX_ENTRIES:
            self.moves.clear()
        if len(self.feats) > self.MAX_ENTRIES:
            self.feats.clear()


def _negamax_adaptive(board, player, depth, alpha, beta, stats, ply,
                       ranker, tt, history, caches, moves=None, ml_min_depth=4):
    stats.nodes_total += 1
    stats.nodes_by_depth[ply] = stats.nodes_by_depth.get(ply, 0) + 1

    orig_alpha = alpha
    key = zobrist_hash(board, player)
    tt_score, tt_move, alpha, beta = tt.probe(key, depth, alpha, beta)
    stats.tt_probes = tt.probes
    if tt_score is not None:
        stats.tt_hits = tt.hits
        return tt_score

    # OPTIMISATION: ONE move generation per node.
    if moves is None:
        moves = caches.moves.get(key)
        if moves is None:
            moves = generate_moves(board, player)
            caches.moves[key] = moves
    else:
        caches.moves[key] = moves
    if not moves:
        return -50_000 + ply
    if depth == 0:
        stats.leaves += 1
        return evaluate(board) * player

    hist_max = history.max
    n_moves = len(moves)

    # --- Move ordering -----------------------------------------------------
    # Ordering is: [TT move] + remaining moves ranked by LightGBM/softmax.
    # When the TT move is available it is searched FIRST and the ranking
    # of the remaining moves is only computed if that move did not cause a cutoff.
    tt_idx = -1
    tt_dup = False
    if tt_move is not None and n_moves > 1:
        hits = [i for i, mv in enumerate(moves)
                if mv.start == tt_move.start and mv.end == tt_move.end
                and mv.captured == tt_move.captured]
        if len(hits) == 1:
            tt_idx = hits[0]
        elif len(hits) > 1:
            tt_dup = True

    hist_scores = hist_scores_for(moves, history, hist_max)
    rem_moves = None
    if depth < ml_min_depth or ranker is None or ranker.model is None:
        if tt_idx >= 0:
            seq = [(moves[tt_idx], None)]
            lazy = True
            rem_moves = [(moves[i], None) for i in range(n_moves) if i != tt_idx]
        else:
            seq = [(m, None) for m in moves]
            lazy = False
    else:
        if tt_idx >= 0:
            seq = [(moves[tt_idx], None)]
            lazy = True
        else:
            ordered, _conf, opps = ranker.rank_moves(board, key, moves, player,
                                                     hist_scores, caches.feats)
            seq = list(zip(ordered, opps))
            if tt_dup:
                for i, (mv, _o) in enumerate(seq):
                    if (mv.start == tt_move.start and mv.end == tt_move.end
                            and mv.captured == tt_move.captured):
                        seq.insert(0, seq.pop(i))
                        break
            lazy = False

    best = -INF
    best_move = None
    first = True
    cut = False
    while True:
        for m, child_moves in seq:
            child = apply_move(board, m, player)
            if not first and beta - alpha > 1:
                # NegaScout null-window probe
                val = -_negamax_adaptive(child, -player, depth - 1, -alpha - 1, -alpha, stats,
                                          ply + 1, ranker, tt, history, caches,
                                          child_moves, ml_min_depth)
                if alpha < val < beta:
                    # Fail-high re-search with full window
                    val = -_negamax_adaptive(child, -player, depth - 1, -beta, -val, stats,
                                              ply + 1, ranker, tt, history, caches,
                                              child_moves, ml_min_depth)
            else:
                val = -_negamax_adaptive(child, -player, depth - 1, -beta, -alpha, stats,
                                          ply + 1, ranker, tt, history, caches,
                                          child_moves, ml_min_depth)
            first = False
            if val > best:
                best = val
                best_move = m
            if best > alpha:
                alpha = best
            if alpha >= beta:
                stats.cutoffs += 1
                if not m.captured:
                    history.bump((m.start, m.end), depth * depth)
                cut = True
                break
        if cut or not lazy:
            break
        # TT move did not cut off:
        if rem_moves is not None:
            seq = rem_moves
            lazy = False
        else:
            tt_mv = moves[tt_idx]
            ordered, _conf, opps = ranker.rank_moves(board, key, moves, player,
                                                     hist_scores, caches.feats)
            seq = [(mv, op) for mv, op in zip(ordered, opps) if mv is not tt_mv]
            lazy = False

    ent = tt.table.get(key)
    if ent is not None and ent[0] == depth:
        lo, up = ent[1], ent[2]
    else:
        lo, up = -INF, INF
    if best <= orig_alpha:
        up = best
    elif best >= beta:
        lo = best
    else:
        lo = up = best
    tt.store(key, depth, lo, up, best_move)
    stats.tt_hits = tt.hits
    stats.tt_probes = tt.probes
    caches.trim()
    return best


def adaptive_negamax_id(board, player, max_depth, ranker, initial_window=30, ml_min_depth=4):
    stats = SearchStats()
    tt = BoundsTT()
    history = HistoryTable()
    caches = _SearchCaches()
    t0 = time.perf_counter()
    score_guess = evaluate(board) * player
    final_score = score_guess

    for depth in range(1, max_depth + 1):
        window = initial_window
        alpha = score_guess - window
        beta = score_guess + window
        while True:
            depth_stats = SearchStats()
            val = _negamax_adaptive(board, player, depth, alpha, beta, depth_stats,
                                     0, ranker, tt, history, caches, None, ml_min_depth)
            stats.nodes_total += depth_stats.nodes_total
            stats.leaves += depth_stats.leaves
            stats.cutoffs += depth_stats.cutoffs

            fail_low = val <= alpha and alpha > -INF
            fail_high = val >= beta and beta < INF
            if fail_low or fail_high:
                stats.researches += 1
                window *= 2
                if fail_low:
                    alpha = val - window
                else:
                    beta = val + window
                if window > 20_000:      # safety: fall back to full window
                    alpha, beta = -INF, INF
                continue
            final_score = val
            stats.nodes_by_depth[depth] = depth_stats.nodes_total
            stats.leaves_by_depth[depth] = depth_stats.leaves
            break
        score_guess = final_score

    stats.final_depth = max_depth
    stats.score = final_score
    stats.tt_hits = tt.hits
    stats.tt_probes = tt.probes
    stats.elapsed = time.perf_counter() - t0
    return stats



# Raw branching factor measurement (no pruning) — used to derive
# Korf's theoretical best case sqrt(b).

def raw_branching_factor(board, player, depth):
    counters = {"nodes": 0, "branch_sum": 0, "branch_events": 0}

    def rec(bd, pl, d):
        counters["nodes"] += 1
        if d == 0 or game_over(bd, pl):
            return
        moves = generate_moves(bd, pl)
        counters["branch_sum"] += len(moves)
        counters["branch_events"] += 1
        for m in moves:
            rec(apply_move(bd, m, pl), -pl, d - 1)

    rec(board, player, depth)
    b = counters["branch_sum"] / counters["branch_events"] if counters["branch_events"] else 0
    return b, counters["nodes"]
