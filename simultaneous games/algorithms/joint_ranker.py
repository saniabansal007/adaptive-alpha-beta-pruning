"""Joint-action learned move ordering.

The existing ranker scores *individual* cards and orders cells with the product of two marginal
scores.  Here a model sees the *pair* (own card a, opponent card b) together with the position and
predicts

* ``mass``  - how much of the equilibrium probability mass sits on the joint action (a, b),
              i.e. x*_a * y*_b of an optimal solution of the node's matrix game.  It can use the
              relation between a and b (who wins the prize, how close the cards are, how many
              cards each side holds between them), which a product of marginals cannot express.
* ``payoff`` - the cell payoff Q(a, b) = round delta + value of the child position.  This is used
               only as an *estimate* to centre adaptive probe windows; it is never trusted for
               bounds, so exactness does not depend on it.

Features contain only public, current-state information (same leakage rules as the marginal
ranker; names are checked against FORBIDDEN tokens, and training/test splits are by prize-order
instance).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from algorithms.common import ActionOrdering
from config import SEED
from goofspiel.game import Goofspiel
from goofspiel.state import mask_to_cards

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - optional dependency
    lgb = None
    HAS_LIGHTGBM = False

JOINT_FEATURES = [
    "n", "round_index", "rounds_remaining", "prize", "next_prize", "remaining_prize_sum",
    "card_own", "card_opp", "card_gap", "own_minus_prize", "opp_minus_prize", "outcome_sign",
    "round_gain", "own_rank_norm", "opp_rank_norm", "own_sum", "opp_sum", "sum_diff",
    "own_above_prize", "opp_above_prize", "opp_below_own_card", "own_below_opp_card",
    "opp_has_same_card", "child_sum_diff", "child_own_above_next", "child_opp_above_next",
    "own_card_frac", "opp_card_frac",
]


def joint_features_batch(game: Goofspiel, hands1: np.ndarray, hands2: np.ndarray) -> np.ndarray:
    """Vectorised joint features for S states that all hold k cards per hand.

    ``hands1``/``hands2`` are arrays of hand bitmasks (same popcount k).  Returns an array of shape
    (S * k * k, len(JOINT_FEATURES)); rows are ordered state-major, then (player-1 card, player-2
    card) row-major.  This is the single implementation behind training and inference.
    """
    h1 = np.asarray(hands1, dtype=np.int64)
    h2 = np.asarray(hands2, dtype=np.int64)
    S = len(h1)
    n = game.n
    shifts = np.arange(n, dtype=np.int64)
    bits1 = (h1[:, None] >> shifts) & 1
    bits2 = (h2[:, None] >> shifts) & 1
    k = int(bits1[0].sum())
    c1 = (np.nonzero(bits1)[1] + 1).reshape(S, k).astype(float)
    c2 = (np.nonzero(bits2)[1] + 1).reshape(S, k).astype(float)
    r = n - k
    prize = float(game.prize_order[r])
    next_prize = float(game.prize_order[r + 1]) if r + 1 < n else 0.0
    rem_sum = float(sum(game.prize_order[r:]))
    a = np.broadcast_to(c1[:, :, None], (S, k, k))
    b = np.broadcast_to(c2[:, None, :], (S, k, k))
    own_sum = c1.sum(axis=1)[:, None, None] * np.ones((S, k, k))
    opp_sum = c2.sum(axis=1)[:, None, None] * np.ones((S, k, k))
    sign = np.sign(a - b)
    denom = max(k - 1, 1)
    ia = np.broadcast_to((np.arange(k) / denom)[None, :, None], (S, k, k))
    jb = np.broadcast_to((np.arange(k) / denom)[None, None, :], (S, k, k))
    own_above = (c1 > prize).sum(axis=1)[:, None, None] * np.ones((S, k, k))
    opp_above = (c2 > prize).sum(axis=1)[:, None, None] * np.ones((S, k, k))
    below_a = (c2[:, None, None, :] < a[..., None]).sum(axis=-1)
    below_b = (c1[:, None, None, :] < b[..., None]).sum(axis=-1)
    same = (c2[:, None, None, :] == a[..., None]).any(axis=-1)
    own_above_next = (c1 > next_prize).sum(axis=1)[:, None, None] - (a > next_prize)
    opp_above_next = (c2 > next_prize).sum(axis=1)[:, None, None] - (b > next_prize)
    const = lambda v: np.full((S, k, k), v, dtype=float)  # noqa: E731
    cols = [
        const(n), const(r), const(k), const(prize), const(next_prize), const(rem_sum), a, b, a - b,
        a - prize, b - prize, sign, prize * sign, ia, jb, own_sum, opp_sum, own_sum - opp_sum,
        own_above, opp_above, below_a, below_b, same, (own_sum - a) - (opp_sum - b), own_above_next,
        opp_above_next, a / n, b / n,
    ]
    return np.stack([np.asarray(c, dtype=float) for c in cols], axis=-1).reshape(S * k * k, len(cols))


def joint_features(game: Goofspiel, hand1: int, hand2: int) -> np.ndarray:
    """Features for every joint action of one node; row-major over (player-1 card, player-2 card)."""
    return joint_features_batch(game, np.array([hand1]), np.array([hand2]))


def _make_joint_regressor(seed: int):
    if HAS_LIGHTGBM:
        return lgb.LGBMRegressor(
            n_estimators=160, num_leaves=24, learning_rate=0.08, min_child_samples=20,
            random_state=seed, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1,
        ), "lightgbm"
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_iter=160, learning_rate=0.1, max_leaf_nodes=24, min_samples_leaf=20,
        early_stopping=False, random_state=seed,
    ), "sklearn-hgb"


@dataclass
class JointModel:
    mass_model: object
    payoff_model: object
    backend: str
    features: list[str]
    train_time: float
    importances: dict[str, float]
    metrics: list[dict] = field(default_factory=list)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.mass_model.predict(X), dtype=float),
            np.asarray(self.payoff_model.predict(X), dtype=float),
        )


def joint_rows_from_record(game: Goofspiel, rec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state, _rows, _cols, matrix, sol = rec
    X = joint_features(game, state.hand1, state.hand2)
    mass = np.outer(sol.row_strategy, sol.col_strategy).ravel()
    return X, mass, np.asarray(matrix, dtype=float).ravel()


def fit_joint(X, mass, payoff, seed: int = SEED) -> JointModel:
    start = time.perf_counter()
    m_model, backend = _make_joint_regressor(seed)
    m_model.fit(X, mass)
    p_model, _ = _make_joint_regressor(seed)
    p_model.fit(X, payoff)
    train_time = time.perf_counter() - start
    imp = None
    if hasattr(m_model, "booster_"):
        imp = np.asarray(m_model.booster_.feature_importance(importance_type="gain"), dtype=float)
    else:
        # permutation-free proxy for sklearn HGB: variance of mass explained by single-feature
        # correlation, normalised (HGB exposes no impurity importance).
        imp = np.array([abs(np.corrcoef(X[:, i], mass)[0, 1]) if X[:, i].std() > 0 else 0.0 for i in range(X.shape[1])])
    imp = np.nan_to_num(imp)
    importances = {n: float(v / max(imp.sum(), 1e-12)) for n, v in zip(JOINT_FEATURES, imp)}
    return JointModel(m_model, p_model, backend, list(JOINT_FEATURES), train_time, importances)


def joint_metrics(model: JointModel, parts) -> dict:
    """Held-out quality: how much equilibrium mass lies in the top-25% cells by predicted score,
    versus a uniform order and the product-of-marginals order (``marg``, aligned with the rows)."""
    caps_j, caps_u, caps_m, mae, mae0 = [], [], [], [], []
    for X, mass, payoff, sizes, marg in parts:
        pm, pq = model.predict(X)
        mae.append(np.abs(pq - payoff).mean())
        mae0.append(np.abs(payoff).mean())
        pos = 0
        for k in sizes:
            sl = slice(pos, pos + k * k)
            pos += k * k
            t = mass[sl]
            if t.sum() <= 0:
                continue
            top = max(1, int(np.ceil(0.25 * k * k)))
            order = np.argsort(-pm[sl], kind="stable")[:top]
            caps_j.append(t[order].sum() / t.sum())
            caps_u.append(top / (k * k))
            if marg is not None:
                order_m = np.argsort(-marg[sl], kind="stable")[:top]
                caps_m.append(t[order_m].sum() / t.sum())
    return {
        "joint_mass_in_top25pct": float(np.mean(caps_j)),
        "uniform_mass_in_top25pct": float(np.mean(caps_u)),
        "marginal_product_mass_in_top25pct": float(np.mean(caps_m)) if caps_m else float("nan"),
        "payoff_mae": float(np.mean(mae)),
        "payoff_mae_zero_baseline": float(np.mean(mae0)),
    }


class JointOrdering(ActionOrdering):
    """Joint-action ordering/estimate provider with canonical-orientation caching.

    ``matrices(h1, h2)`` returns ``(P, Q)``: P[i, j] = predicted priority of the joint action
    (card i of player 1, card j of player 2), Q[i, j] = predicted cell payoff.  If the game is small
    (n <= precompute_limit) all canonical states are predicted in one batched model call up front
    (cost is booked as ranker time); otherwise predictions are made lazily per node.
    """

    name = "joint"

    def __init__(self, model: JointModel, precompute_limit: int = 7) -> None:
        super().__init__()
        self.model = model
        self.precompute_limit = precompute_limit
        self.cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def prepare(self, game: Goofspiel) -> None:
        if game.n > self.precompute_limit:
            return
        start = time.perf_counter()
        full = game.full_mask
        masks_by_k: dict[int, list[int]] = {}
        for mask in range(1, full + 1):
            masks_by_k.setdefault(mask.bit_count(), []).append(mask)
        for k, masks in masks_by_k.items():
            arr = np.asarray(masks, dtype=np.int64)
            i1, i2 = np.triu_indices(len(arr))  # canonical pairs h1 <= h2
            H1, H2 = arr[i1], arr[i2]
            X = joint_features_batch(game, H1, H2)
            pm, pq = self.model.predict(X)
            pm = np.clip(pm, 0.0, None).reshape(len(H1), k, k) + 1e-3
            pq = pq.reshape(len(H1), k, k)
            for idx in range(len(H1)):
                self.cache[(game.prize_order, int(H1[idx]), int(H2[idx]))] = (pm[idx], pq[idx])
        self.calls += 1
        self.time += time.perf_counter() - start

    def matrices(self, game: Goofspiel, hand1: int, hand2: int) -> tuple[np.ndarray, np.ndarray]:
        flip = hand1 > hand2
        c1, c2 = (hand2, hand1) if flip else (hand1, hand2)
        key = (game.prize_order, c1, c2)
        hit = self.cache.get(key)
        if hit is None:
            start = time.perf_counter()
            k = c1.bit_count()
            pm, pq = self.model.predict(joint_features(game, c1, c2))
            hit = (np.clip(pm, 0.0, None).reshape(k, k) + 1e-3, pq.reshape(k, k))
            self.cache[key] = hit
            self.calls += 1
            self.time += time.perf_counter() - start
        p, q = hit
        if flip:
            return p.T, -q.T
        return p, q

    def weights_masks(self, game: Goofspiel, hand1: int, hand2: int):
        p, _ = self.matrices(game, hand1, hand2)
        return p.sum(axis=1), p.sum(axis=0)
