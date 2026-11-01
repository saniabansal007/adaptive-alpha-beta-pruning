"""Simultaneous-move study against Saffidine's best case (replaces the Korf/Plaat sequential study).

Engines run *without* transposition tables on depth-limited searches from mid-game positions, so
their visited-state counts are tree counts comparable with the Saffidine-style best case.  One engine
with the smart TT is added to show how far reuse of transpositions goes below the tree bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from algorithms.backward_induction import BackwardInduction
from algorithms.common import SearchStats
from algorithms.enhanced_search import EnhancedSMAB
from algorithms.joint_ranker import JointOrdering
from algorithms.learned_ranker import LearnedOrdering, RankerBundle
from algorithms.saffidine_bounds import best_case_ebf, best_case_visited, branching_for, full_tree_leaves
from algorithms.smab import INF, SMAB
from config import SEED
from goofspiel.game import Goofspiel
from goofspiel.state import GoofspielState

ENGINES = {
    "exhaustive": "Exhaustive tree (no pruning)",
    "smab": "SMAB (Saffidine-style)",
    "smab_learned": "SMAB + marginal learned order",
    "enh_joint": "SMAB + joint-action order",
    "enh_adaptive": "SMAB + joint order + adaptive probes",
    "enh_full_tt": "Enhanced + smart TT (with reuse)",
}


def position_label(rounds: int) -> str:
    names = {0: "Opening", 1: "Early-mid", 2: "Midgame", 3: "Late-mid"}
    return f"{names.get(rounds, 'Pos')} ({rounds} rounds played)"


def sample_position(game: Goofspiel, rounds: int, seed: int) -> GoofspielState:
    rng = np.random.default_rng(seed)
    state = game.initial_state()
    for _ in range(rounds):
        a = int(rng.choice(game.legal_actions(state, 1)))
        b = int(rng.choice(game.legal_actions(state, 2)))
        state = game.step(state, a, b)
    return state


def _run(engine: str, game: Goofspiel, state: GoofspielState, depth: int, bundle: RankerBundle):
    if engine == "exhaustive":
        bi = BackwardInduction(game, use_cache=False, depth=depth)
        import time

        t0 = time.perf_counter()
        v = bi._value(state, depth)
        bi.stats.total_time = time.perf_counter() - t0
        return v, bi.stats
    if engine == "smab":
        eng = SMAB(game, use_tt=False, depth=depth, name=engine)
    elif engine == "smab_learned":
        eng = SMAB(game, ordering=LearnedOrdering(bundle), use_tt=False, depth=depth, name=engine)
    elif engine == "enh_joint":
        eng = EnhancedSMAB(game, joint=JointOrdering(bundle.joint), use_tt=False, depth=depth, name=engine)
    elif engine == "enh_adaptive":
        eng = EnhancedSMAB(game, joint=JointOrdering(bundle.joint), adaptive=True, use_tt=False, depth=depth, name=engine)
    elif engine == "enh_full_tt":
        eng = EnhancedSMAB(game, joint=JointOrdering(bundle.joint), adaptive=True, use_tt=True, depth=depth, name=engine)
    else:
        raise ValueError(engine)
    eng.start()
    v = eng._search(state, -INF, INF, depth)
    eng.finish()
    return v, eng.stats


def run_simultaneous_study(n: int, max_depth: int, rounds_list: tuple[int, ...], bundle: RankerBundle, seed: int = SEED):
    game = Goofspiel(n)
    depth_rows, summary_rows = [], []
    for rounds in rounds_list:
        state = sample_position(game, rounds, seed + rounds)
        remaining = n - rounds
        top = min(max_depth, remaining)
        label = position_label(rounds)
        finals = {}
        for engine in ENGINES:
            for d in range(1, top + 1):
                v, st = _run(engine, game, state, d, bundle)
                finals.setdefault(d, set()).add(round(v, 6))
                bc = best_case_visited(branching_for(remaining, d))
                depth_rows.append(
                    {
                        "position": label, "rounds_played": rounds, "engine": engine, "depth": d,
                        "visited": st.visited_states, "entries_evaluated": st.entries_evaluated,
                        "solver_calls": st.solver_calls, "seconds": st.total_time, "value": v,
                        "best_case_visited": bc, "full_tree_leaves": full_tree_leaves(branching_for(remaining, d)),
                    }
                )
            last = [r for r in depth_rows if r["position"] == label and r["engine"] == engine][-1]
            summary_rows.append(
                {
                    "position": label, "rounds_played": rounds, "engine": engine, "final_depth": top,
                    "visited_final": last["visited"], "ebf": last["visited"] ** (1.0 / top),
                    "best_case_visited": last["best_case_visited"],
                    "saffidine_best_case_ebf": best_case_ebf(remaining, top),
                    "ratio_to_best_case": last["visited"] / last["best_case_visited"],
                    "time_total": sum(r["seconds"] for r in depth_rows if r["position"] == label and r["engine"] == engine),
                    "entries_final": last["entries_evaluated"],
                }
            )
        agree = all(len(v) == 1 for v in finals.values())
        for row in summary_rows:
            if row["position"] == label:
                row["values_agree"] = agree
    return pd.DataFrame(summary_rows), pd.DataFrame(depth_rows)
