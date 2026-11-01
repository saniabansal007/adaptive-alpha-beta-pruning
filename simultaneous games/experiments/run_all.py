from __future__ import annotations

import time

import pandas as pd

from algorithms.learned_ranker import RankerBundle
from config import CSV_DIR, FIGURES_DIR, LOGS_DIR, MODELS_DIR, PRESETS, ensure_dirs
from experiments import plots
from experiments.benchmark import (
    improvement_table, reduction_vs_exhaustive, run_benchmark, run_growth, run_tt_study, summarize,
)
from experiments.simultaneous_study import run_simultaneous_study
from experiments.train_ranker import train_and_save


def run_all(preset: str = "quick", retrain: bool = True) -> list[str]:
    cfg = PRESETS[preset]
    ensure_dirs()
    log_path = LOGS_DIR / f"run_{preset}.log"
    log_file = open(log_path, "w")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"preset={preset}")
    bundle = None if retrain else RankerBundle.load(MODELS_DIR / "ranker.pkl")
    if bundle is None:
        bundle = train_and_save(cfg, log)
    log(f"ranker backend={bundle.backend} train_time={bundle.train_time:.3f}s")
    df = run_benchmark(cfg, bundle, log)
    df.to_csv(CSV_DIR / "benchmark_raw.csv", index=False)
    summary = summarize(df)
    summary.to_csv(CSV_DIR / "benchmark_summary.csv", index=False)
    red = reduction_vs_exhaustive(summary)
    red.to_csv(CSV_DIR / "reduction_vs_exhaustive.csv", index=False)
    growth = run_growth(cfg, log)
    growth.to_csv(CSV_DIR / "growth_ebf.csv", index=False)
    improvement_table(summary).to_csv(CSV_DIR / "enhanced_vs_existing.csv", index=False)
    tt_df = run_tt_study(cfg, bundle, log)
    tt_df.to_csv(CSV_DIR / "tt_policy_study.csv", index=False)
    log("simultaneous-move study vs Saffidine best case")
    st_summary, st_depth = run_simultaneous_study(cfg.study_n, cfg.study_depth, cfg.study_rounds, bundle)
    st_summary.to_csv(CSV_DIR / "saffidine_comparison_summary.csv", index=False)
    st_depth.to_csv(CSV_DIR / "saffidine_comparison_by_depth.csv", index=False)
    imp = pd.read_csv(CSV_DIR / "feature_importance.csv")
    jimp = pd.read_csv(CSV_DIR / "joint_feature_importance.csv")
    ranker_metrics = pd.read_csv(CSV_DIR / "ranker_metrics.csv")
    paths = plots.make_all(summary, red, imp, growth, st_summary, st_depth, tt_df, jimp, ranker_metrics, cfg)
    for p in paths:
        log(f"figure: {p}")
    log("done")
    log_file.close()
    return paths
