from __future__ import annotations

import itertools
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from algorithms.backward_induction import BackwardInduction
from algorithms.common import ActionOrdering
from config import SEED
from goofspiel.game import Goofspiel
from goofspiel.state import mask_to_cards
from algorithms.joint_ranker import (
    JOINT_FEATURES, JointModel, fit_joint, joint_metrics, joint_rows_from_record,
)

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except Exception:
    lgb = None
    HAS_LIGHTGBM = False

ACTION_FEATURES = [
    "n",
    "round_index",
    "rounds_remaining",
    "prize",
    "next_prize",
    "remaining_prize_sum",
    "card",
    "card_minus_prize",
    "card_rank_norm",
    "own_sum",
    "opp_sum",
    "sum_diff",
    "own_mean",
    "opp_mean",
    "own_above_prize",
    "opp_above_prize",
    "opp_below_card",
    "opp_equal_card",
    "prize_rel_mean",
    "player",
]

STATE_FEATURES = [
    "n",
    "round_index",
    "rounds_remaining",
    "prize",
    "next_prize",
    "remaining_prize_sum",
    "own_sum",
    "opp_sum",
    "sum_diff",
    "own_mean",
    "opp_mean",
    "own_above_prize",
    "opp_above_prize",
    "prize_rel_mean",
]

FORBIDDEN_FEATURE_TOKENS = ("target", "value", "strategy", "score_diff", "label", "future", "solution")


def check_feature_names(names: list[str]) -> None:
    for name in names:
        low = name.lower()
        for token in FORBIDDEN_FEATURE_TOKENS:
            if token in low:
                raise ValueError(f"feature {name} looks target-derived or hidden-information based")


def _context(game: Goofspiel, hand1: int, hand2: int):
    c1 = np.asarray(mask_to_cards(hand1), dtype=float)
    c2 = np.asarray(mask_to_cards(hand2), dtype=float)
    r = game.n - len(c1)
    prize = float(game.prize_order[r])
    next_prize = float(game.prize_order[r + 1]) if r + 1 < game.n else 0.0
    rem = game.prize_order[r:]
    return c1, c2, r, prize, next_prize, float(sum(rem)), float(np.mean(rem))


def action_features(game: Goofspiel, hand1: int, hand2: int, player: int) -> tuple[tuple[int, ...], np.ndarray]:
    c1, c2, r, prize, next_prize, rem_sum, rem_mean = _context(game, hand1, hand2)
    own, opp = (c1, c2) if player == 1 else (c2, c1)
    k = len(own)
    feats = np.empty((k, len(ACTION_FEATURES)))
    own_sum, opp_sum = own.sum(), opp.sum()
    feats[:, 0] = game.n
    feats[:, 1] = r
    feats[:, 2] = k
    feats[:, 3] = prize
    feats[:, 4] = next_prize
    feats[:, 5] = rem_sum
    feats[:, 6] = own
    feats[:, 7] = own - prize
    feats[:, 8] = np.arange(k) / max(k - 1, 1)
    feats[:, 9] = own_sum
    feats[:, 10] = opp_sum
    feats[:, 11] = own_sum - opp_sum
    feats[:, 12] = own_sum / k
    feats[:, 13] = opp_sum / k
    feats[:, 14] = float((own > prize).sum())
    feats[:, 15] = float((opp > prize).sum())
    feats[:, 16] = np.searchsorted(opp, own, side="left")
    feats[:, 17] = np.isin(own, opp).astype(float)
    feats[:, 18] = prize / rem_mean
    feats[:, 19] = player
    return tuple(int(c) for c in own), feats


def state_features(game: Goofspiel, hand1: int, hand2: int) -> np.ndarray:
    c1, c2, r, prize, next_prize, rem_sum, rem_mean = _context(game, hand1, hand2)
    k = len(c1)
    return np.array(
        [
            game.n,
            r,
            k,
            prize,
            next_prize,
            rem_sum,
            c1.sum(),
            c2.sum(),
            c1.sum() - c2.sum(),
            c1.sum() / k,
            c2.sum() / k,
            float((c1 > prize).sum()),
            float((c2 > prize).sum()),
            prize / rem_mean,
        ]
    )


@dataclass
class InstanceSplit:
    n: int
    train: list[tuple[int, ...]]
    test: list[tuple[int, ...]]


def make_split(n: int, n_train: int, n_test: int, seed: int = SEED) -> InstanceSplit:
    default = tuple(range(n, 0, -1))
    rng = np.random.default_rng(seed + 97 * n)
    if n <= 5:
        perms = [p for p in itertools.permutations(range(1, n + 1)) if p != default]
        order = rng.permutation(len(perms))
        pool = [perms[i] for i in order]
    else:
        seen = {default}
        pool = []
        while len(pool) < n_train + n_test + 5:
            p = tuple(int(x) for x in rng.permutation(np.arange(1, n + 1)))
            if p not in seen:
                seen.add(p)
                pool.append(p)
    test = [default] + pool[: max(n_test - 1, 0)]
    train = pool[max(n_test - 1, 0) : max(n_test - 1, 0) + n_train]
    assert_no_leakage(train, test)
    return InstanceSplit(n, train, test)


def assert_no_leakage(train: list, test: list) -> None:
    overlap = set(train) & set(test)
    if overlap:
        raise ValueError(f"train/test instance leakage: {sorted(overlap)[:3]}")


def _make_regressor(seed: int):
    if HAS_LIGHTGBM:
        return lgb.LGBMRegressor(
            n_estimators=200,
            num_leaves=15,
            learning_rate=0.06,
            min_child_samples=10,
            subsample=1.0,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        ), "lightgbm"
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=seed), "sklearn"


@dataclass
class RankerBundle:
    action_model: object
    value_model: object
    backend: str
    action_features: list[str]
    state_features: list[str]
    train_time: float
    importances: dict[str, float]
    train_instances: list[tuple[int, tuple[int, ...]]]
    test_instances: list[tuple[int, tuple[int, ...]]]
    metrics: list[dict] = field(default_factory=list)
    joint: JointModel | None = None

    def predict_actions(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.action_model.predict(X), dtype=float)

    def predict_value(self, game: Goofspiel, hand1: int, hand2: int) -> float:
        x = state_features(game, hand1, hand2)[None, :]
        return float(self.value_model.predict(x)[0])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "RankerBundle | None":
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            return None


class LearnedOrdering(ActionOrdering):
    name = "learned"

    def __init__(self, bundle: RankerBundle) -> None:
        super().__init__()
        self.bundle = bundle
        self.cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def weights_masks(self, game: Goofspiel, hand1: int, hand2: int):
        key = (game.prize_order, hand1, hand2)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        start = time.perf_counter()
        _, f1 = action_features(game, hand1, hand2, 1)
        _, f2 = action_features(game, hand1, hand2, 2)
        pred = self.bundle.predict_actions(np.vstack([f1, f2]))
        k = len(f1)
        w1 = np.clip(pred[:k], 0.0, None) + 1e-3
        w2 = np.clip(pred[k:], 0.0, None) + 1e-3
        self.calls += 1
        self.time += time.perf_counter() - start
        self.cache[key] = (w1, w2)
        return w1, w2


def collect_instance(n: int, order: tuple[int, ...]):
    game = Goofspiel(n, order)
    bi = BackwardInduction(game, use_cache=True, collect=True)
    bi.solve()
    action_x, action_y, action_group = [], [], []
    state_x, state_y = [], []
    joint_x, joint_mass, joint_payoff, joint_sizes = [], [], [], []
    for gid, (key, rec) in enumerate(sorted(bi.records.items())):
        state, rows, cols, matrix, sol = rec
        _, f1 = action_features(game, state.hand1, state.hand2, 1)
        _, f2 = action_features(game, state.hand1, state.hand2, 2)
        action_x.extend([f1, f2])
        action_y.extend([sol.row_strategy, sol.col_strategy])
        action_group.extend([np.full(len(f1), 2 * gid), np.full(len(f2), 2 * gid + 1)])
        state_x.append(state_features(game, state.hand1, state.hand2))
        state_y.append(sol.value)
        jx, jm, jq = joint_rows_from_record(game, rec)
        joint_x.append(jx)
        joint_mass.append(jm)
        joint_payoff.append(jq)
        joint_sizes.append(len(f1))
    return (
        np.vstack(action_x),
        np.concatenate(action_y),
        np.concatenate(action_group),
        np.vstack(state_x),
        np.asarray(state_y),
        (np.vstack(joint_x), np.concatenate(joint_mass), np.concatenate(joint_payoff), joint_sizes),
    )


def _rank_metrics(model_scores: Callable[[np.ndarray], np.ndarray], X, y, groups) -> dict:
    pred = model_scores(X)
    hits, mass, total = 0, 0.0, 0
    for g in np.unique(groups):
        mask = groups == g
        yy, pp = y[mask], pred[mask]
        top = int(np.argmax(pp))
        hits += int(yy[top] > 1e-6)
        mass += float(yy[top])
        total += 1
    return {"top1_in_support": hits / total, "top1_mass": mass / total, "groups": total}


def train_bundle(
    orders_per_n: tuple[tuple[int, int], ...],
    n_test: int,
    seed: int = SEED,
    log: Callable[[str], None] = print,
) -> RankerBundle:
    train_parts, test_parts = [], []
    train_inst, test_inst = [], []
    for n, count in orders_per_n:
        split = make_split(n, count, n_test, seed)
        for order in split.train:
            train_parts.append((n, collect_instance(n, order)))
            train_inst.append((n, order))
        for order in split.test:
            test_parts.append((n, collect_instance(n, order)))
            test_inst.append((n, order))
        log(f"collected n={n}: train={len(split.train)} test={len(split.test)}")
    assert_no_leakage(train_inst, test_inst)
    check_feature_names(ACTION_FEATURES)
    check_feature_names(STATE_FEATURES)
    check_feature_names(JOINT_FEATURES)
    X = np.vstack([p[1][0] for p in train_parts])
    y = np.concatenate([p[1][1] for p in train_parts])
    SX = np.vstack([p[1][3] for p in train_parts])
    SY = np.concatenate([p[1][4] for p in train_parts])
    start = time.perf_counter()
    action_model, backend = _make_regressor(seed)
    action_model.fit(X, y)
    value_model, _ = _make_regressor(seed)
    value_model.fit(SX, SY)
    train_time = time.perf_counter() - start
    JX = np.vstack([p[1][5][0] for p in train_parts])
    JM = np.concatenate([p[1][5][1] for p in train_parts])
    JQ = np.concatenate([p[1][5][2] for p in train_parts])
    joint = fit_joint(JX, JM, JQ, seed)
    if hasattr(action_model, "booster_"):
        imp = action_model.booster_.feature_importance(importance_type="gain")
    else:
        imp = action_model.feature_importances_
    imp = np.asarray(imp, dtype=float)
    importances = {name: float(v / max(imp.sum(), 1e-12)) for name, v in zip(ACTION_FEATURES, imp)}
    bundle = RankerBundle(
        action_model, value_model, backend, list(ACTION_FEATURES), list(STATE_FEATURES),
        train_time, importances, train_inst, test_inst, joint=joint,
    )
    metrics = []
    for n in sorted({p[0] for p in test_parts}):
        parts = [p[1] for p in test_parts if p[0] == n]
        Xt = np.vstack([p[0] for p in parts])
        yt = np.concatenate([p[1] for p in parts])
        gt = np.concatenate([p[2] + 100000 * i for i, p in enumerate(parts)])
        SXt = np.vstack([p[3] for p in parts])
        SYt = np.concatenate([p[4] for p in parts])
        learned = _rank_metrics(bundle.predict_actions, Xt, yt, gt)
        heuristic = _rank_metrics(lambda A: -np.abs(A[:, 7]) - 1e-3 * A[:, 6] * -1, Xt, yt, gt)
        natural = _rank_metrics(lambda A: -A[:, 6], Xt, yt, gt)
        pv = np.asarray(value_model.predict(SXt))
        # joint-vs-marginal comparison on the same held-out states
        jparts = []
        for p in parts:
            sizes = p[5][3]
            pred = bundle.predict_actions(p[0])
            marg, off = [], 0
            for k in sizes:
                w1 = np.clip(pred[off : off + k], 0, None) + 1e-3
                w2 = np.clip(pred[off + k : off + 2 * k], 0, None) + 1e-3
                marg.append(np.outer(w1, w2).ravel())
                off += 2 * k
            jparts.append((p[5][0], p[5][1], p[5][2], sizes, np.concatenate(marg)))
        jm = joint_metrics(joint, jparts)
        metrics.append(
            {
                "joint_top25_mass": jm["joint_mass_in_top25pct"],
                "marginal_product_top25_mass": jm["marginal_product_mass_in_top25pct"],
                "uniform_top25_mass": jm["uniform_mass_in_top25pct"],
                "joint_payoff_mae": jm["payoff_mae"],
                "joint_payoff_mae_zero_baseline": jm["payoff_mae_zero_baseline"],
                "n": n,
                "test_rows": int(len(yt)),
                "learned_top1_in_support": learned["top1_in_support"],
                "heuristic_top1_in_support": heuristic["top1_in_support"],
                "natural_top1_in_support": natural["top1_in_support"],
                "learned_top1_mass": learned["top1_mass"],
                "heuristic_top1_mass": heuristic["top1_mass"],
                "natural_top1_mass": natural["top1_mass"],
                "value_mae": float(np.mean(np.abs(pv - SYt))),
                "value_mae_zero_baseline": float(np.mean(np.abs(SYt))),
            }
        )
    bundle.metrics = metrics
    log(f"trained {backend} ranker in {train_time:.2f}s on {len(y)} action rows")
    return bundle
