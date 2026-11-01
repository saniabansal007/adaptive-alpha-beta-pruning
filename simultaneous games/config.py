from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CSV_DIR = RESULTS_DIR / "csv"
LOGS_DIR = RESULTS_DIR / "logs"
MODELS_DIR = RESULTS_DIR / "models"

SEED = 20240611
TOL = 1e-7
EPS = 1e-9


def ensure_dirs() -> None:
    for path in (FIGURES_DIR, CSV_DIR, LOGS_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RunConfig:
    name: str
    benchmark_ns: tuple[int, ...]
    trials: int
    instances_per_n: int
    no_cache_max_n: int
    train_orders_per_n: tuple[tuple[int, int], ...]
    growth_cases: tuple[tuple[int, tuple[int, ...]], ...]
    study_n: int
    study_depth: int
    study_rounds: tuple[int, ...]
    top_k: int
    tt_study_n: int
    tt_fracs: tuple[float, ...]


QUICK = RunConfig(
    name="quick",
    benchmark_ns=(3, 4, 5),
    trials=2,
    instances_per_n=2,
    no_cache_max_n=4,
    train_orders_per_n=((3, 3), (4, 6), (5, 6)),
    growth_cases=((3, (1, 2, 3)), (4, (1, 2, 3, 4)), (5, (1, 2, 3, 4))),
    study_n=5,
    study_depth=3,
    study_rounds=(0, 1, 2),
    top_k=3,
    tt_study_n=5,
    tt_fracs=(0.2, 0.35, 0.5, 0.75, 1.0),
)

FULL = RunConfig(
    name="full",
    benchmark_ns=(3, 4, 5, 6),
    trials=3,
    instances_per_n=3,
    no_cache_max_n=5,
    train_orders_per_n=((3, 3), (4, 8), (5, 8), (6, 6)),
    growth_cases=((3, (1, 2, 3)), (4, (1, 2, 3, 4)), (5, (1, 2, 3, 4, 5)), (6, (1, 2, 3))),
    study_n=6,
    study_depth=4,
    study_rounds=(0, 1, 2, 3),
    top_k=3,
    tt_study_n=6,
    tt_fracs=(0.2, 0.35, 0.5, 0.75, 1.0),
)

# Only the simultaneous-move game is studied.  The alternating-move "sequential" reference model
# (non-equivalent to the simultaneous game) and its Korf / Plaat-style comparisons are switched off;
# the module is kept for reference only.
INCLUDE_SEQUENTIAL_REFERENCE = False
# TT slot budget of the enhanced search, as a fraction of the C(2N,N) states a plain table holds.
ENHANCED_TT_FRAC = 1.0

PRESETS = {"quick": QUICK, "full": FULL}
