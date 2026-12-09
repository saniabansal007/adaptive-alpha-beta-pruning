"""
ranker.py — Feature extraction for checkers moves + a LightGBM move ranker
whose raw scores are converted to move-selection confidences via Softmax.

Categorical features (piece type, board region, move direction, capture
flag, promotion flag, exposure flag) are all numerically encoded:
  - binary categoricals -> {0, 1}
  - the 3-way board-region categorical -> ordinal {0, 1, 2}
This keeps every feature as a plain float LightGBM can split on.
"""

import math
import numpy as np

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except Exception:
    lgb = None
    HAS_LIGHTGBM = False

from engine import (
    SQ_TO_RC, apply_move, evaluate, generate_moves, _is_king, _piece_owner,
    P1_MAN_DIRS, P2_MAN_DIRS,
)

FEATURE_NAMES = [
    "is_capture",            # binary categorical -> 0/1
    "num_captures",          # count
    "piece_is_king",         # binary categorical -> 0/1
    "creates_king",          # binary categorical -> 0/1
    "material_diff_after",   # signed int, mover perspective
    "king_diff_after",       # signed int, mover perspective
    "opp_reply_count",       # opponent mobility after the move (proxy)
    "dest_region",           # ordinal categorical: 0=back,1=mid,2=promo row
    "dest_centrality",       # continuous, higher = more central
    "exposes_to_capture",    # binary categorical -> 0/1
    "moves_forward",         # binary categorical -> 0/1
    "history_score",         # from search history heuristic, normalized
    "static_eval_before",    # mover-perspective static eval, pre-move
    "static_eval_after",     # mover-perspective static eval, post-move
    "eval_delta",            # after - before
]
N_FEATURES = len(FEATURE_NAMES)


def _region(sq, player):
    """Ordinal encode destination row into 3 bins relative to the mover's
    direction of travel: 0 = own back rows, 1 = middle, 2 = far/promotion
    rows. This is a categorical feature encoded as an ordinal integer."""
    r, _ = SQ_TO_RC[sq]
    row = r if player > 0 else 7 - r
    if row <= 2:
        return 0
    if row <= 4:
        return 1
    return 2


def _centrality(sq):
    r, c = SQ_TO_RC[sq]
    return 4.0 - (abs(r - 3.5) + abs(c - 3.5))


def _would_be_captured(board_after, sq, player, opp_moves=None):
    """Cheap check: can the opponent make an immediate capture landing on
    or through `sq`? We approximate by checking if any opponent capture
    move captures `sq`.

    OPTIMISATION: callers that already generated the opponent's legal moves
    pass them in (`opp_moves`) so they are not generated a second time."""
    if opp_moves is None:
        opp_moves = generate_moves(board_after, -player)
    for m in opp_moves:
        if sq in m.captured:
            return True
    return False


def _static_features(board, move, player, before_eval):
    """History-independent part of the feature vector (index 11, the
    history score, is left as 0.0 and filled in by the caller) plus the
    opponent's legal replies, which the search re-uses for the child node.

    OPTIMISATIONS vs. the original extract_features (values identical):
      * `before_eval` is passed in (computed once per node, not once per move)
      * the opponent's moves are generated ONCE and shared by
        `opp_reply_count` and `exposes_to_capture`
      * piece counts use list.count() instead of 4 generator sums
    """
    board_after = apply_move(board, move, player)
    after_eval = evaluate(board_after) * player

    is_capture = 1 if move.captured else 0
    num_captures = len(move.captured)
    piece_is_king = 1 if move.was_king else 0
    creates_king = 1 if move.becomes_king else 0

    mover_men_after = board_after.count(player)
    mover_kings_after = board_after.count(2 * player)
    opp_men_after = board_after.count(-player)
    opp_kings_after = board_after.count(-2 * player)
    material_diff_after = (mover_men_after + 1.6 * mover_kings_after) - \
                           (opp_men_after + 1.6 * opp_kings_after)
    king_diff_after = mover_kings_after - opp_kings_after

    opp_moves = generate_moves(board_after, -player)      # generated once
    opp_reply_count = len(opp_moves)

    dest_region = _region(move.end, player)
    dest_centrality = _centrality(move.end)
    exposes = 1 if _would_be_captured(board_after, move.end, player, opp_moves) else 0

    r_start, _ = SQ_TO_RC[move.start]
    r_end, _ = SQ_TO_RC[move.end]
    forward = 1 if ((r_end - r_start) * player > 0) else 0

    feats = [
        is_capture, num_captures, piece_is_king, creates_king,
        material_diff_after, king_diff_after, opp_reply_count,
        dest_region, dest_centrality, exposes, forward,
        0.0, before_eval, after_eval, after_eval - before_eval,
    ]
    return feats, opp_moves


def hist_scores_for(moves, history_table, hist_max):
    """Normalised history-heuristic score for each move (feature #11)."""
    out = []
    get = history_table.get
    for m in moves:
        hist_raw = get((m.start, m.end), 0)
        out.append(hist_raw / hist_max if hist_max > 0 else 0.0)
    return out


def extract_features(board, move, player, history_table, hist_max,
                     before_eval=None):
    """Build the numeric feature vector for `move` played by `player`
    from position `board` (board is NOT mutated). Same signature/output as
    the original; `before_eval` is optional so callers can pass a value
    computed once per node."""
    if before_eval is None:
        before_eval = evaluate(board) * player   # mover-perspective
    feats, _opp = _static_features(board, move, player, before_eval)
    feats[11] = hist_scores_for([move], history_table, hist_max)[0]
    return feats


def softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)
    m = scores.max() if len(scores) else 0.0
    ex = np.exp(scores - m)
    s = ex.sum()
    if s <= 0:
        return np.ones_like(ex) / max(len(ex), 1)
    return ex / s


class LightGBMMoveRanker:
    """Wraps a LightGBM LambdaRank model that scores candidate moves at a
    node. Scores are converted to move-selection confidences via Softmax,
    and moves are ordered by descending confidence before Alpha-Beta
    visits them."""

    def __init__(self):
        self.model = None

    def train(self, X, y, group_sizes, num_leaves=15, n_estimators=120):
        if HAS_LIGHTGBM:
            train_set = lgb.Dataset(X, label=y, group=group_sizes)
            params = dict(
                objective="lambdarank",
                metric="ndcg",
                ndcg_eval_at=[3],
                num_leaves=num_leaves,
                learning_rate=0.08,
                min_data_in_leaf=5,
                verbose=-1,
            )
            self.model = lgb.train(params, train_set, num_boost_round=n_estimators)
        else:
            from sklearn.tree import DecisionTreeRegressor
            self.model = DecisionTreeRegressor(max_depth=5, random_state=42)
            self.model.fit(X, y)

    def _predict(self, feats):
        arr = np.asarray(feats, dtype=np.float32)
        if hasattr(self.model, 'tree_'):
            return self.model.tree_.predict(arr).ravel()
        if HAS_LIGHTGBM:
            return self.model.predict(arr.astype(np.float64), num_threads=1).ravel()
        return self.model.predict(arr).ravel()

    def score_moves(self, board, moves, player, history_table, hist_max):
        """Return (ordered_moves, confidences) sorted by descending
        LightGBM-softmax confidence. (Original API, kept for compatibility.)"""
        if not moves:
            return [], []
        if len(moves) == 1 or self.model is None:
            return list(moves), [1.0] * len(moves)
        hs = hist_scores_for(moves, history_table, hist_max)
        ordered, conf, _opps = self.rank_moves(board, None, moves, player, hs, None)
        return ordered, conf

    def rank_moves(self, board, key, moves, player, hist_scores, cache):
        """Rank `moves` for the node `board` (side to move = player).

        hist_scores : history feature per move, snapshotted by the caller so
                      the ranking is identical even if it is computed after
                      some children were searched.
        cache       : optional dict shared for one search. Maps
                      (position key, move) -> (static feature row, opponent
                      replies) so positions revisited by iterative deepening
                      or transpositions never recompute features.

        Returns (ordered_moves, confidences, opp_moves_per_ordered_move);
        the last item lets the child node skip its own move generation.
        """
        n = len(moves)
        if n == 0:
            return [], [], []
        if n == 1 or self.model is None:
            return list(moves), [1.0] * n, [None] * n

        before_eval = evaluate(board) * player          # once per node
        rows, opps = [], []
        for i, m in enumerate(moves):
            ent = None
            if cache is not None:
                ck = (key, m.start, m.end, m.captured)
                ent = cache.get(ck)
            if ent is None:
                ent = _static_features(board, m, player, before_eval)
                if cache is not None:
                    cache[ck] = ent
            row = ent[0][:]
            row[11] = hist_scores[i]
            rows.append(row)
            opps.append(ent[1])

        raw = self._predict(rows)
        conf = softmax(raw)
        order = np.argsort(-conf)
        return ([moves[i] for i in order],
                [float(conf[i]) for i in order],
                [opps[i] for i in order])
