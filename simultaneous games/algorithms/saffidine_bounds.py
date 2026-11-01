"""Best-case reference for simultaneous-move alpha-beta (Saffidine-style SMAB).

Why this replaces Korf's formula
--------------------------------
Korf-Chickering / Knuth-Moore best-case counts are for *alternating* trees.  Our game is the
simultaneous-move game, where a node is a k x k matrix of joint actions, so the best case has to be
derived for matrix nodes.  Saffidine, Finnsson and Buro (AAAI 2012) generalise alpha-beta to this
setting (SMAB): a node's matrix value is bracketed by the value of the lower-bound matrix and of
the upper-bound matrix, and the best case is a pure-strategy saddle point.

Derivation used here (my own reading of the SMAB bounds, written from the structure of the
algorithm, *not copied from the paper* - I could not retrieve the paper text, so please check the
constants against the published best-case statement before quoting them):

* To prove a bound at a node (value >= v, "fail-high") one row of the matrix must be shown >= v in
  every column: k cells, each needing a bound proof of the same kind one round deeper.
  Likewise a fail-low proof needs one column of k cells.  So  L(d) = k * L(d-1).
* To compute an exact value (principal-variation node) the saddle cell is exact and the other
  k-1 row cells and k-1 column cells need one-sided proofs:
  E(d) = E(d-1) + 2 (k-1) L(d-1).

For uniform branching b these give  L = b^d  and  E = 2 b^d - 1 leaves (the square root of the
b^(2d) joint-action leaves of the unpruned tree), the exact analogue of Knuth-Moore for
simultaneous moves.  For Goofspiel the branching shrinks with the rounds left (k, k-1, ..., 1), so
the recurrences below take a per-level branching sequence.

Counting convention.  ``visited_states`` in this project counts calls of the search routine, i.e.
internal nodes at depth >= 1 (children that are terminal or at the horizon are resolved when the
parent's matrix is built, without a call).  ``best_case_visited`` uses the same convention, so
its ratio to a measured count is meaningful.  It is a tree count: a transposition table can (and
does) go below it because the same state is reused instead of re-searched.
"""

from __future__ import annotations

from typing import Sequence


def branching_for(remaining_rounds: int, depth: int) -> list[int]:
    """Per-level branching (k, k-1, ...) for ``depth`` rounds from a position with k rounds left."""
    return [remaining_rounds - t for t in range(min(depth, remaining_rounds))]


def best_case_visited(branching: Sequence[int]) -> float:
    """Best-case number of search calls for an exact value (PV node at the root)."""
    lc = 0.0  # one-sided proof, nodes below the last level: nothing is visited
    ec = 0.0
    for k in reversed(branching):
        ec, lc = 1.0 + ec + 2.0 * (k - 1) * lc, 1.0 + k * lc
    return ec


def best_case_leaves(branching: Sequence[int]) -> float:
    """Best-case number of leaf evaluations (E = 2 b^d - 1 for uniform b)."""
    ll = 1.0
    el = 1.0
    for k in reversed(branching):
        el, ll = el + 2.0 * (k - 1) * ll, k * ll
    return el


def full_tree_leaves(branching: Sequence[int]) -> float:
    out = 1.0
    for k in branching:
        out *= k * k
    return out


def best_case_ebf(remaining_rounds: int, depth: int) -> float:
    d = min(depth, remaining_rounds)
    return best_case_visited(branching_for(remaining_rounds, d)) ** (1.0 / d)
