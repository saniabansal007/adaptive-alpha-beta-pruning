from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import FIGURES_DIR
from algorithms.saffidine_bounds import best_case_visited, branching_for
from experiments.benchmark import ABLATION_CHAIN, LABELS
from experiments.simultaneous_study import ENGINES

COLORS = {
    "exhaustive_nocache": "#8c8c8c",
    "exhaustive_cached": "#4d4d4d",
    "smab_no_tt": "#c9a227",
    "smab": "#2b6fd6",
    "best_first_mtd": "#4b3aa8",
    "smab_heuristic": "#1fb57a",
    "smab_learned": "#e8672e",
    "combined": "#c2185b",
    "combined_approx_topk": "#00838f",
    "sequential_alpha_beta": "#b0b0b0",
    "combined_fastlp": "#8e6bbf",
    "enhanced_tt": "#2e9e44",
    "enhanced_joint": "#d98e04",
    "enhanced_full": "#d62728",
}
STUDY_COLORS = {
    "exhaustive": "#8c8c8c", "smab": "#2b6fd6", "smab_learned": "#e8672e",
    "enh_joint": "#d98e04", "enh_adaptive": "#c2185b", "enh_full_tt": "#d62728",
}
NOTE = "Hatched = approximate variant (top-k). Dashed lines mark it."


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.25)
    ax.set_axisbelow(True)


def hatch_for(algo: str) -> str:
    if algo == "combined_approx_topk":
        return "xx"
    return ""


def legend_label(algo: str) -> str:
    return LABELS[algo]


def save(fig, name: str) -> str:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def line_vs_n(summary, metric, ylabel, title, fname, log=True, exclude=()):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for algo, g in summary.groupby("algorithm"):
        if algo in exclude:
            continue
        g = g.sort_values("n")
        ls = "--" if algo == "combined_approx_topk" else "-"
        ax.errorbar(g.n, g[metric + "_mean"], yerr=g[metric + "_std"], marker="o", ls=ls,
                    color=COLORS[algo], label=legend_label(algo), capsize=3, lw=1.8)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Game size N (cards per hand)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted(summary.n.unique()))
    style(ax, "both")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.01, -0.02, NOTE + "; dashed lines mark them. Error bars: std over instances.", fontsize=8)
    return save(fig, fname)


def grouped_bars(ax, summary, metric, algos, ns, log=False, ylabel=""):
    width = 0.8 / len(algos)
    for k, algo in enumerate(algos):
        vals, errs = [], []
        for n in ns:
            r = summary[(summary.algorithm == algo) & (summary.n == n)]
            vals.append(r[metric + "_mean"].iloc[0] if len(r) else np.nan)
            errs.append(r[metric + "_std"].iloc[0] if len(r) else 0)
        x = np.arange(len(ns)) + k * width - 0.4 + width / 2
        ax.bar(x, vals, width, yerr=errs, color=COLORS[algo], hatch=hatch_for(algo), label=legend_label(algo),
               edgecolor="white", capsize=2)
    ax.set_xticks(np.arange(len(ns)))
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    style(ax)


def fig_pruning(summary):
    algos = [a for a in summary.algorithm.unique() if a not in ("exhaustive_cached", "exhaustive_nocache", "sequential_alpha_beta")]
    ns = sorted(summary.n.unique())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    grouped_bars(ax, summary, "prune_pct", algos, ns, ylabel="Joint-action entries pruned (% of matrix cells in expanded nodes)")
    ax.set_title("Pruning percentage versus N")
    ax.set_xlabel("Game size N")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "pruning_pct_vs_n.png")


def fig_tt(summary):
    algos = [a for a in summary.algorithm.unique() if a not in ("exhaustive_nocache", "smab_no_tt", "sequential_alpha_beta")]
    ns = sorted(summary.n.unique())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    grouped_bars(ax, summary, "tt_hit_rate", algos, ns, ylabel="Transposition-table hit rate (hits / probes)")
    ax.set_title("Transposition-table hit rate")
    ax.set_xlabel("Game size N")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "tt_hit_rate.png")


def fig_breakdown(summary):
    n = summary.n.max()
    s = summary[(summary.n == n) & (summary.algorithm != "sequential_alpha_beta")].copy()
    s = s.sort_values("runtime_s_mean")
    fig, ax = plt.subplots(figsize=(10, 5.8))
    parts = [("matrix_time_mean", "Matrix-game solving", "#2b6fd6"), ("lp_time_mean", "Dominance LP work", "#e8672e"),
             ("ranker_time_mean", "Ranker inference", "#1fb57a"), ("overhead_time_mean", "Other search overhead", "#9e9e9e")]
    left = np.zeros(len(s))
    y = np.arange(len(s))
    for col, lab, color in parts:
        ax.barh(y, s[col].values, left=left, color=color, label=lab)
        left += s[col].values
    ax.set_yticks(y)
    ax.set_yticklabels([legend_label(a) for a in s.algorithm])
    ax.set_xlabel("Mean runtime per solve (seconds)")
    ax.set_title(f"Runtime breakdown at N={n}")
    ax.legend(fontsize=9)
    style(ax, "x")
    return save(fig, "runtime_breakdown.png")


def fig_importance(imp: pd.DataFrame):
    imp = imp.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.feature, imp.importance, color="#e8672e")
    ax.set_xlabel("Normalised gain importance")
    ax.set_title("Action-ranker feature importance")
    style(ax, "x")
    return save(fig, "feature_importance.png")


def fig_reduction(red):
    algos = list(red.algorithm.unique())
    ns = sorted(red.n.unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, col, title in ((axes[0], "node_reduction_pct", "Visited states"), (axes[1], "entry_reduction_pct", "Joint-action entries evaluated")):
        width = 0.8 / len(algos)
        for k, algo in enumerate(algos):
            vals = [red[(red.algorithm == algo) & (red.n == n)][col].mean() for n in ns]
            ax.bar(np.arange(len(ns)) + k * width - 0.4 + width / 2, vals, width, color=COLORS[algo],
                   hatch=hatch_for(algo), edgecolor="white", label=legend_label(algo))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(ns)))
        ax.set_xticklabels([f"N={n}" for n in ns])
        ax.set_ylabel("Reduction vs cached exhaustive BI (%)")
        ax.set_title(title)
        style(ax)
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Node-count reduction versus exhaustive baseline (negative = more than baseline)")
    return save(fig, "node_reduction_vs_exhaustive.png")


def fig_speedup(red):
    algos = list(red.algorithm.unique())
    ns = sorted(red.n.unique())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.8 / len(algos)
    for k, algo in enumerate(algos):
        vals = [red[(red.algorithm == algo) & (red.n == n)].runtime_speedup.mean() for n in ns]
        ax.bar(np.arange(len(ns)) + k * width - 0.4 + width / 2, vals, width, color=COLORS[algo],
               hatch=hatch_for(algo), edgecolor="white", label=legend_label(algo))
    ax.axhline(1.0, color="k", ls="--", lw=1, label="Cached exhaustive BI = 1.0")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(ns)))
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel("Runtime speedup vs cached exhaustive BI (x, log; <1 = slower)")
    ax.set_title("Runtime speedup versus exhaustive baseline")
    style(ax)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "runtime_speedup_vs_exhaustive.png")


def fig_grouped(summary):
    n = summary.n.max()
    s = summary[summary.n == n]
    algos = [a for a in LABELS if a in set(s.algorithm)]
    panels = [("visited_states_mean", "Visited states", True), ("entries_evaluated_mean", "Joint-action entries evaluated", True),
              ("runtime_s_mean", "Runtime (s)", True), ("lp_calls_total_mean", "LP calls", False)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (col, title, log) in zip(axes.ravel(), panels):
        vals = [s[s.algorithm == a][col].iloc[0] for a in algos]
        ax.bar(range(len(algos)), vals, color=[COLORS[a] for a in algos], hatch=None)
        for i, a in enumerate(algos):
            if hatch_for(a):
                ax.patches[i].set_hatch(hatch_for(a))
        ax.set_xticks(range(len(algos)))
        ax.set_xticklabels([legend_label(a) for a in algos], rotation=40, ha="right", fontsize=8)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        style(ax)
    handles = [Patch(facecolor="white", edgecolor="k", hatch="xx", label="Top-k: approximate")]
    axes[0, 0].legend(handles=handles, fontsize=8)
    fig.suptitle(f"Grouped algorithm comparison at N={n}")
    fig.tight_layout()
    return save(fig, "grouped_algorithm_comparison.png")


def fig_growth(growth):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for algo, ls in (("exhaustive_nocache", "-"), ("smab_no_tt", "--")):
        g = growth[growth.algorithm == algo]
        for n, gg in g.groupby("n"):
            gg = gg.sort_values("depth")
            axes[0].plot(gg.depth, gg.visited_states, ls=ls, marker="o", label=f"{LABELS[algo]} N={n}")
            axes[1].plot(gg.depth, gg.ebf, ls=ls, marker="o", label=f"{LABELS[algo]} N={n}")
    for n, gg in growth[growth.algorithm == "smab_no_tt"].groupby("n"):
        gg = gg.sort_values("depth")
        bc = [best_case_visited(branching_for(n, int(d))) for d in gg.depth]
        axes[0].plot(gg.depth, bc, color="k", ls=":", marker="x", lw=1.2, label=f"Saffidine best case N={n}" if n == 4 else None)
        axes[1].plot(gg.depth, [b ** (1.0 / d) for b, d in zip(bc, gg.depth)], color="k", ls=":", marker="x", lw=1.2,
                     label="Saffidine best case" if n == 4 else None)
    for n, gg in growth[growth.algorithm == "exhaustive_nocache"].groupby("n"):
        gg = gg.sort_values("depth")
        axes[2].plot(gg.depth, gg.joint_action_branching, marker="s", label=f"N={n}")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Visited states (log)")
    axes[1].set_ylabel("Effective branching factor (visited^(1/d))")
    axes[2].set_ylabel("Joint-action branching (geometric mean of k^2)")
    for ax in axes:
        ax.set_xlabel("Search depth (rounds)")
        style(ax, "both")
    axes[0].set_title("Node growth (no transposition table)")
    axes[1].set_title("Empirical effective branching factor")
    axes[2].set_title("Matrix-node branching (k x k joint actions)")
    axes[0].legend(fontsize=6)
    axes[1].legend(fontsize=7)
    axes[2].legend(fontsize=8)
    return save(fig, "growth_and_branching.png")


def fig_saffidine(summary: pd.DataFrame, depth_df: pd.DataFrame, depth: int, n: int):
    """Simultaneous-move engines versus Saffidine's best case (no Korf / Plaat references)."""
    modes = list(ENGINES)
    positions = list(dict.fromkeys(summary.position))
    x = np.arange(len(positions))
    w = 0.8 / len(modes)
    fig, axes = plt.subplots(2, 3, figsize=(21, 10.5))

    def val(m, p, col):
        return summary[(summary.engine == m) & (summary.position == p)][col].iloc[0]

    def bars(ax, col, log=False, ylabel=""):
        for k, m in enumerate(modes):
            ax.bar(x + (k - (len(modes) - 1) / 2) * w, [val(m, p, col) for p in positions], w,
                   color=STUDY_COLORS[m], label=ENGINES[m])
        ax.set_xticks(x)
        ax.set_xticklabels(positions, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        style(ax)

    ax = axes[0, 0]
    bars(ax, "ebf", ylabel="Effective branching factor (visited^(1/depth))")
    ax.plot(x, [val(modes[0], p, "saffidine_best_case_ebf") for p in positions], "k--o", label="Saffidine best case")
    ax.set_title("EBF vs. Saffidine's best case", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    bars(ax, "visited_final", log=True, ylabel="Visited states at final depth (log)")
    ax.plot(x, [val(modes[0], p, "best_case_visited") for p in positions], "k--o", label="Saffidine best case")
    ax.set_title("Nodes searched at final depth", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[0, 2]
    bars(ax, "time_total", log=True, ylabel="Search time (s, log), depths 1..final")
    ax.set_title("Search time", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    p0 = positions[0]
    for m in modes:
        g = depth_df[(depth_df.position == p0) & (depth_df.engine == m)].sort_values("depth")
        ax.plot(g.depth, g.visited, marker="o", color=STUDY_COLORS[m], label=ENGINES[m])
    g = depth_df[(depth_df.position == p0) & (depth_df.engine == modes[0])].sort_values("depth")
    ax.plot(g.depth, g.best_case_visited, "k--s", label="Saffidine best case")
    ax.set_yscale("log")
    ax.set_xlabel("Search depth (rounds)")
    ax.set_ylabel("Visited states (log)")
    ax.set_title(f"Growth with depth - {p0}", fontsize=10)
    ax.set_xticks(sorted(g.depth.unique()))
    ax.legend(fontsize=7)
    style(ax, "both")

    ax = axes[1, 1]
    for k, m in enumerate(modes[1:]):
        ax.scatter(x, [val(m, p, "ratio_to_best_case") for p in positions], s=55, color=STUDY_COLORS[m], label=ENGINES[m], zorder=3)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label="Saffidine best case = 1.0")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(positions, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Visited / best-case visited (log)")
    ax.set_title("Distance from Saffidine's best case (<1: TT reuse beats tree bound)", fontsize=10)
    ax.legend(fontsize=7)
    style(ax, "both")

    ax = axes[1, 2]
    avg = summary.groupby("engine").ebf.mean().reindex(modes)
    y = np.arange(len(modes))[::-1]
    ax.barh(y, avg.values, color=[STUDY_COLORS[m] for m in modes], height=0.55)
    for yy, v in zip(y, avg.values):
        ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=9)
    ax.axvline(summary.drop_duplicates("position").saffidine_best_case_ebf.mean(), color="k", ls="--", label="Saffidine best case (mean)")
    ax.set_yticks(y)
    ax.set_yticklabels([ENGINES[m] for m in modes], fontsize=8)
    ax.set_xlabel("Average EBF over positions")
    ax.set_title("Average EBF vs. Saffidine's best case", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    style(ax, "x")
    fig.suptitle(
        f"Simultaneous-move Goofspiel (N={n}, depth <= {depth} rounds): SMAB variants vs. Saffidine's best case\n"
        "Engines without TT report tree counts; the TT engine reuses transpositions and can fall below the tree bound",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, "saffidine_best_case_comparison.png")


def fig_ablation(summary):
    n = summary.n.max()
    s = summary[summary.n == n].set_index("algorithm")
    chain = [a for a in ABLATION_CHAIN if a in s.index]
    panels = [("visited_states_mean", "Visited states", True), ("entries_evaluated_mean", "Joint-action entries evaluated", True),
              ("solver_calls_mean", "Matrix-game solves", True), ("lp_calls_total_mean", "LP / simplex solves", True),
              ("runtime_s_mean", "Runtime per solve (s)", True), ("ranker_time_mean", "Ranker inference time (s)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (col, title, log) in zip(axes.ravel(), panels):
        vals = [s.loc[a, col] for a in chain]
        ax.bar(range(len(chain)), vals, color=[COLORS[a] for a in chain])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.3g}", ha="center", va="bottom", fontsize=8)
        if "exhaustive_cached" in s.index and col != "ranker_time_mean":
            ax.axhline(s.loc["exhaustive_cached", col], color="k", ls="--", lw=1, label="Cached exhaustive BI")
            ax.legend(fontsize=7)
        ax.set_xticks(range(len(chain)))
        ax.set_xticklabels([legend_label(a) for a in chain], rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        style(ax)
    fig.suptitle(f"Ablation at N={n}: existing Combined -> Enhanced (each step adds one ingredient; all exact)")
    fig.tight_layout()
    return save(fig, "ablation_enhancements.png")


def fig_new_vs_existing(summary):
    ns = sorted(summary.n.unique())
    algos = [a for a in ("smab", "best_first_mtd", "combined", "enhanced_full") if a in set(summary.algorithm)]
    panels = [("visited_states_mean", "Visited states"), ("entries_evaluated_mean", "Joint-action entries evaluated"),
              ("solver_calls_mean", "Matrix-game solves"), ("runtime_s_mean", "Runtime per solve (s)")]
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    for ax, (col, title) in zip(axes, panels):
        for algo in algos:
            g = summary[summary.algorithm == algo].sort_values("n")
            ax.plot(g.n, g[col], marker="o", color=COLORS[algo], label=legend_label(algo), lw=2.2 if algo == "enhanced_full" else 1.4)
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xlabel("Game size N")
        ax.set_title(title)
        style(ax, "both")
    axes[0].legend(fontsize=7)
    fig.suptitle("Existing SMAB-family algorithms vs. the Enhanced search (log scale)")
    fig.tight_layout()
    return save(fig, "enhanced_vs_existing.png")


def fig_tt_policy(tt):
    n = int(tt.n.iloc[0])
    g = tt.groupby(["policy", "capacity_frac"])[["visited_states", "runtime_s", "tt_hit_rate", "tt_entries"]].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = {"lru": "#8c8c8c", "depth": "#2b6fd6", "smart": "#d62728"}
    for ax, col, title in zip(axes, ("visited_states", "runtime_s", "tt_hit_rate"),
                              ("Visited states", "Runtime (s)", "TT hit rate")):
        for pol in ("lru", "depth", "smart"):
            d = g[(g.policy == pol)].sort_values("capacity_frac")
            ax.plot(d.capacity_frac, d[col], marker="o", color=colors[pol], label={"lru": "LRU (recency only)", "depth": "Work-preferred", "smart": "Smart (work with aging)"}[pol])
        u = g[g.policy == "unbounded"]
        if len(u):
            ax.axhline(u[col].iloc[0], color="k", ls="--", label="Unbounded table")
        if col != "tt_hit_rate":
            ax.set_yscale("log")
        ax.set_xlabel("TT slot budget (fraction of C(2N,N) states)")
        ax.set_title(title)
        style(ax, "both")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Transposition-table replacement policies at N={n} (4-way buckets, mirror-state symmetry on; exact in every run)")
    fig.tight_layout()
    return save(fig, "tt_replacement_policies.png")


def fig_joint_ranker(metrics, jimp):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    ns = metrics.n.values
    x = np.arange(len(ns))
    w = 0.27
    ax = axes[0]
    ax.bar(x - w, metrics.uniform_top25_mass, w, color="#b0b0b0", label="Uniform order")
    ax.bar(x, metrics.marginal_product_top25_mass, w, color="#e8672e", label="Product of marginal ranker scores")
    ax.bar(x + w, metrics.joint_top25_mass, w, color="#d62728", label="Joint-action ranker")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel("Equilibrium mass inside top-25% ranked cells")
    ax.set_title("Held-out quality of cell ranking (test prize orders)")
    ax.legend(fontsize=8)
    style(ax)
    ax = axes[1]
    top = jimp.sort_values("importance").tail(12)
    ax.barh(top.feature, top.importance, color="#d62728")
    ax.set_xlabel("Normalised importance" + (" (|corr| proxy)" if str(jimp.backend.iloc[0]).startswith("sklearn") else " (gain)"))
    ax.set_title("Joint-action ranker: top features")
    style(ax, "x")
    fig.tight_layout()
    return save(fig, "joint_ranker_quality.png")


def make_all(summary, red, bundle_importances, growth, st_summary, st_depth, tt_df, joint_imp, ranker_metrics, cfg):
    paths = []
    paths.append(line_vs_n(summary, "visited_states", "Visited states (log scale)", "Visited states versus N", "nodes_vs_n.png"))
    paths.append(line_vs_n(summary, "runtime_s", "Runtime per solve (s, log scale)", "Runtime versus N", "runtime_vs_n.png"))
    paths.append(line_vs_n(summary, "entries_evaluated", "Joint-action entries evaluated (log scale)", "Joint-action evaluations versus N",
                           "joint_action_evals_vs_n.png"))
    paths.append(fig_pruning(summary))
    paths.append(fig_tt(summary))
    paths.append(fig_breakdown(summary))
    paths.append(fig_importance(bundle_importances))
    paths.append(fig_reduction(red))
    paths.append(fig_speedup(red))
    paths.append(fig_grouped(summary))
    paths.append(fig_growth(growth))
    paths.append(fig_saffidine(st_summary, st_depth, cfg.study_depth, cfg.study_n))
    paths.append(fig_ablation(summary))
    paths.append(fig_new_vs_existing(summary))
    paths.append(fig_tt_policy(tt_df))
    paths.append(fig_joint_ranker(ranker_metrics, joint_imp))
    return paths
