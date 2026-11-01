from __future__ import annotations

import tracemalloc

import numpy as np
import pandas as pd

from algorithms.backward_induction import BackwardInduction
from algorithms.best_first import MemoryEnhancedSMAB
from algorithms.combined_search import ApproximateTopKSearch, CombinedSearch
from algorithms.common import HeuristicOrdering, SearchResult
from algorithms.learned_ranker import LearnedOrdering, RankerBundle, make_split
from algorithms.enhanced_search import EnhancedSearch
from algorithms.sequential_alpha_beta_baseline import SequentialSearch
from algorithms.smab import SMAB
from config import ENHANCED_TT_FRAC, INCLUDE_SEQUENTIAL_REFERENCE, SEED, RunConfig
from goofspiel.game import Goofspiel

LABELS = {
    "exhaustive_nocache": "Exhaustive BI (no cache)",
    "exhaustive_cached": "Exhaustive BI (cached)",
    "smab_no_tt": "SMAB (no TT)",
    "smab": "SMAB",
    "best_first_mtd": "Best-first MTD-style SMAB",
    "smab_heuristic": "SMAB + heuristic order",
    "smab_learned": "SMAB + learned order",
    "combined": "Combined (learned order + MTD + guess)",
    "combined_approx_topk": "Combined top-k (APPROXIMATE)",
    "combined_fastlp": "Combined + fast solver (impl. only)",
    "enhanced_tt": "+ smart TT (symmetry, bounded, reuse)",
    "enhanced_joint": "+ joint-action learned order",
    "enhanced_full": "+ adaptive effort = Enhanced (full)",
}
if INCLUDE_SEQUENTIAL_REFERENCE:
    LABELS["sequential_alpha_beta"] = "Sequential AB (NON-EQUIVALENT)"

# Ablation chain: each step adds one ingredient to the previous one (all exact).
ABLATION_CHAIN = ["combined", "combined_fastlp", "enhanced_tt", "enhanced_joint", "enhanced_full"]

EXACT_GROUP = [
    "exhaustive_cached", "smab", "best_first_mtd", "smab_heuristic", "smab_learned", "combined",
    "combined_fastlp", "enhanced_tt", "enhanced_joint", "enhanced_full",
]

_ENH = dict(tt_capacity_frac=ENHANCED_TT_FRAC)


def make_runner(name: str, game: Goofspiel, bundle: RankerBundle, top_k: int):
    if name == "exhaustive_nocache":
        return BackwardInduction(game, use_cache=False)
    if name == "exhaustive_cached":
        return BackwardInduction(game, use_cache=True)
    if name == "smab_no_tt":
        return SMAB(game, use_tt=False, name=name)
    if name == "smab":
        return SMAB(game, name=name)
    if name == "best_first_mtd":
        return MemoryEnhancedSMAB(game, name=name)
    if name == "smab_heuristic":
        return SMAB(game, ordering=HeuristicOrdering(), name=name)
    if name == "smab_learned":
        return SMAB(game, ordering=LearnedOrdering(bundle), name=name)
    if name == "combined":
        return CombinedSearch(game, bundle, name=name)
    if name == "combined_approx_topk":
        return ApproximateTopKSearch(game, bundle, top_k, name=name)
    if name == "combined_fastlp":
        return EnhancedSearch(game, bundle, name=name, smart_tt=False, joint_order=False, adaptive=False,
                              marginal_learned_order=True)
    if name == "enhanced_tt":
        return EnhancedSearch(game, bundle, name=name, smart_tt=True, joint_order=False, adaptive=False,
                              marginal_learned_order=True, **_ENH)
    if name == "enhanced_joint":
        return EnhancedSearch(game, bundle, name=name, smart_tt=True, joint_order=True, adaptive=False, **_ENH)
    if name == "enhanced_full":
        return EnhancedSearch(game, bundle, name=name, smart_tt=True, joint_order=True, adaptive=True, **_ENH)
    if name == "sequential_alpha_beta":
        return SequentialSearch(game, "alphabeta")
    raise ValueError(name)


def run_once(name: str, game: Goofspiel, bundle: RankerBundle, top_k: int) -> SearchResult:
    runner = make_runner(name, game, bundle, top_k)
    if name == "sequential_alpha_beta":
        return runner.solve_full()
    return runner.solve()


def peak_memory_kb(name: str, game: Goofspiel, bundle: RankerBundle, top_k: int) -> float:
    tracemalloc.start()
    try:
        run_once(name, game, bundle, top_k)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def strategy_optimal(result: SearchResult, ref_matrix: np.ndarray, ref_value: float, ref_cards1, ref_cards2) -> float:
    if result.root_strategy1 is None or result.root_strategy2 is None or ref_matrix is None:
        return float("nan")
    x = np.zeros(len(ref_cards1))
    y = np.zeros(len(ref_cards2))
    for c, p in zip(result.root_cards1, result.root_strategy1):
        x[ref_cards1.index(c)] = p
    for c, p in zip(result.root_cards2, result.root_strategy2):
        y[ref_cards2.index(c)] = p
    ok1 = (x @ ref_matrix).min() >= ref_value - 1e-6
    ok2 = (ref_matrix @ y).max() <= ref_value + 1e-6
    return float(ok1 and ok2)


def algorithms_for(n: int, cfg: RunConfig) -> list[str]:
    names = list(LABELS)
    if n > cfg.no_cache_max_n:
        names = [a for a in names if a not in ("exhaustive_nocache", "smab_no_tt")]
    return names


def run_benchmark(cfg: RunConfig, bundle: RankerBundle, log=print) -> pd.DataFrame:
    rows = []
    for n in cfg.benchmark_ns:
        split = make_split(n, 0, cfg.instances_per_n, SEED)
        for inst_id, order in enumerate(split.test):
            game = Goofspiel(n, order)
            ref_bi = BackwardInduction(game, use_cache=True)
            ref = ref_bi.solve()
            ref_matrix = ref_bi.root_matrix
            ref_value = ref.value
            c1, c2 = list(ref.root_cards1), list(ref.root_cards2)
            for name in algorithms_for(n, cfg):
                mem = peak_memory_kb(name, game, bundle, cfg.top_k) if inst_id == 0 else float("nan")
                for trial in range(cfg.trials):
                    res = run_once(name, game, bundle, cfg.top_k)
                    st = res.stats
                    row = {
                        "algorithm": name,
                        "label": LABELS[name],
                        "n": n,
                        "instance": inst_id,
                        "prize_order": " ".join(map(str, order)),
                        "trial": trial,
                        "depth": res.depth,
                        "status": "exact" if res.exact else "depth_limited_or_approximate",
                        "exact_for_simultaneous": res.exact_for_simultaneous,
                        "root_value": res.value,
                        "reference_value": ref_value,
                        "value_error": abs(res.value - ref_value),
                        "root_strategy_optimal": strategy_optimal(res, ref_matrix, ref_value, c1, c2),
                        "runtime_s": st.total_time,
                        "peak_memory_kb": mem,
                        "ranker_train_time_s": bundle.train_time if ("learned" in name or name.startswith(("combined", "enhanced"))) else 0.0,
                    }
                    row.update(st.to_dict())
                    row["peak_memory_kb"] = mem
                    rows.append(row)
                log(f"n={n} inst={inst_id} {name}: done")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "runtime_s", "visited_states", "expanded_nodes", "entries_evaluated", "entries_total", "prune_pct",
        "solver_calls", "lp_calls_total", "tt_hits", "tt_hit_rate", "matrix_time", "lp_time", "ranker_time",
        "overhead_time", "value_error", "cutoff_high", "cutoff_low", "cutoff_tt", "closed_exact",
        "dominated_rows", "dominated_cols", "mtd_iterations", "tt_entries", "tt_mirror_hits", "tt_replacements",
        "dom_reused", "hint_used", "probe_searches", "probe_resolved", "solver_cache_hits",
    ]
    inst = df.groupby(["algorithm", "label", "n", "instance"])[metrics].mean().reset_index()
    grouped = inst.groupby(["algorithm", "label", "n"])
    mean = grouped[metrics].mean().add_suffix("_mean")
    std = grouped[metrics].std(ddof=0).add_suffix("_std")
    out = pd.concat([mean, std], axis=1).reset_index()
    extra = df.groupby(["algorithm", "n"]).agg(
        exact_for_simultaneous=("exact_for_simultaneous", "first"),
        strategy_optimal_rate=("root_strategy_optimal", "mean"),
        peak_memory_kb=("peak_memory_kb", "mean"),
    ).reset_index()
    return out.merge(extra, on=["algorithm", "n"])


def reduction_vs_exhaustive(summary: pd.DataFrame) -> pd.DataFrame:
    base = summary[summary.algorithm == "exhaustive_cached"].set_index("n")
    rows = []
    for _, r in summary.iterrows():
        if r.algorithm in ("exhaustive_cached", "exhaustive_nocache", "sequential_alpha_beta"):
            continue
        b = base.loc[r.n]
        rows.append(
            {
                "algorithm": r.algorithm,
                "label": r.label,
                "n": r.n,
                "node_reduction_pct": 100.0 * (1 - r.visited_states_mean / b.visited_states_mean),
                "entry_reduction_pct": 100.0 * (1 - r.entries_evaluated_mean / b.entries_evaluated_mean),
                "runtime_speedup": b.runtime_s_mean / r.runtime_s_mean,
            }
        )
    return pd.DataFrame(rows)


def run_growth(cfg: RunConfig, log=print) -> pd.DataFrame:
    rows = []
    for n, depths in cfg.growth_cases:
        game = Goofspiel(n)
        for d in depths:
            for name, runner in (
                ("exhaustive_nocache", BackwardInduction(game, use_cache=False, depth=d)),
                ("smab_no_tt", SMAB(game, use_tt=False, depth=d, name="smab_no_tt")),
            ):
                res = runner.solve()
                st = res.stats
                rows.append(
                    {
                        "algorithm": name, "n": n, "depth": d,
                        "visited_states": st.visited_states, "expanded_nodes": st.expanded_nodes,
                        "entries_evaluated": st.entries_evaluated, "runtime_s": st.total_time,
                        "ebf": st.visited_states ** (1.0 / d),
                        "joint_action_branching": float(np.prod([(n - k) ** 2 for k in range(d)]) ** (1.0 / d)),
                    }
                )
            log(f"growth n={n} depth={d}")
    return pd.DataFrame(rows)


def improvement_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Enhanced (full) versus the existing algorithms it extends, per N."""
    cols = ["visited_states_mean", "expanded_nodes_mean", "entries_evaluated_mean", "solver_calls_mean",
            "lp_calls_total_mean", "runtime_s_mean"]
    rows = []
    for n in sorted(summary.n.unique()):
        new = summary[(summary.algorithm == "enhanced_full") & (summary.n == n)]
        if new.empty:
            continue
        for ref_name in ("smab", "best_first_mtd", "combined", "exhaustive_cached"):
            ref = summary[(summary.algorithm == ref_name) & (summary.n == n)]
            if ref.empty:
                continue
            row = {"n": n, "versus": ref_name}
            for c in cols:
                row[c.replace("_mean", "") + "_new"] = float(new[c].iloc[0])
                row[c.replace("_mean", "") + "_ref"] = float(ref[c].iloc[0])
                row[c.replace("_mean", "") + "_reduction_pct"] = 100.0 * (1 - float(new[c].iloc[0]) / float(ref[c].iloc[0]))
            row["runtime_speedup"] = float(ref.runtime_s_mean.iloc[0] / new.runtime_s_mean.iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


def run_tt_study(cfg: RunConfig, bundle: RankerBundle, log=print) -> pd.DataFrame:
    """Replacement-policy sweep: same search, TT slot budget varied (fraction of C(2N,N))."""
    n = cfg.tt_study_n
    split = make_split(n, 0, cfg.instances_per_n, SEED)
    rows = []
    for inst_id, order in enumerate(split.test):
        game = Goofspiel(n, order)
        ref_value = BackwardInduction(game).solve().value
        settings = [(p, f) for p in ("lru", "depth", "smart") for f in cfg.tt_fracs] + [("unbounded", None)]
        for policy, frac in settings:
            res = EnhancedSearch(
                game, bundle, name=f"tt_{policy}", smart_tt=True, joint_order=False, adaptive=False,
                tt_capacity_frac=frac, tt_policy="smart" if policy == "unbounded" else policy,
            ).solve()
            st = res.stats
            rows.append(
                {
                    "n": n, "instance": inst_id, "policy": policy, "capacity_frac": 1.5 if frac is None else frac,
                    "unbounded": frac is None, "visited_states": st.visited_states, "expanded_nodes": st.expanded_nodes,
                    "runtime_s": st.total_time, "tt_hit_rate": st.tt_hit_rate, "tt_entries": st.tt_entries,
                    "tt_replacements": st.tt_replacements, "value_error": abs(res.value - ref_value),
                }
            )
        log(f"tt study n={n} inst={inst_id}")
    return pd.DataFrame(rows)
