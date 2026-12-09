"""
train_data.py — generates (position, move, relevance-label) training data
for the LightGBM move ranker via cheap random self-play + 1-ply lookahead
labeling (no deep search needed just to teach the ranker "obviously good
vs. bad" move shapes: captures, promotions, safety, mobility).
"""

import random
import numpy as np

from engine import start_board, generate_moves, apply_move, evaluate, game_over
from ranker import extract_features, N_FEATURES

random.seed(7)


def _random_playout_position(max_plies=40):
    board = start_board()
    player = 1
    plies = random.randint(0, max_plies)
    for _ in range(plies):
        moves = generate_moves(board, player)
        if not moves:
            break
        board = apply_move(board, random.choice(moves), player)
        player = -player
    return board, player


def _label_moves_by_1ply_lookahead(board, moves, player):
    """Label each move by the negamax value one ply deeper (mover
    perspective): eval after move, minus the best opponent reply's
    effect. Cheap but enough signal to separate blunders from good
    tactical/positional moves."""
    scores = []
    for m in moves:
        b2 = apply_move(board, m, player)
        if game_over(b2, -player):
            scores.append(10_000)  # opponent has no moves -> winning
            continue
        opp_moves = generate_moves(b2, -player)
        opp_best = max(
            evaluate(apply_move(b2, om, -player)) * (-(-player))
            for om in opp_moves
        ) if opp_moves else 0
        # from mover's perspective: minimize opponent's best reply value
        scores.append(evaluate(b2) * player - 0.5 * opp_best * player)
    return scores


def generate_training_set(num_positions=220, max_plies=40):
    X, y, groups = [], [], []
    history_table, hist_max = {}, 1
    n_ok = 0
    attempts = 0
    while n_ok < num_positions and attempts < num_positions * 4:
        attempts += 1
        board, player = _random_playout_position(max_plies)
        moves = generate_moves(board, player)
        if len(moves) < 2:
            continue
        scores = _label_moves_by_1ply_lookahead(board, moves, player)
        # convert continuous scores to 5-level relevance bins (lambdarank
        # wants small integer relevance labels)
        order = np.argsort(scores)
        rel = np.zeros(len(scores), dtype=int)
        n = len(scores)
        for rank, idx in enumerate(order):
            rel[idx] = int(4 * rank / max(n - 1, 1))  # 0..4
        feats = [extract_features(board, m, player, history_table, hist_max)
                  for m in moves]
        X.extend(feats)
        y.extend(rel.tolist())
        groups.append(len(moves))
        n_ok += 1
    return np.array(X, dtype=np.float64), np.array(y, dtype=int), groups