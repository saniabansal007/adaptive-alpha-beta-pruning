# PruneX: Adaptive Alpha-Beta Pruning with Learned Move Ordering

**Research Project on Game-Tree Search Across Two Distinct Paradigms:**
1. **Sequential Games**: Checkers (Alternating-Move Minimax)
2. **Simultaneous Games**: Goofspiel (Concurrent Matrix-Game Search)

---

## 1. Quick Start & Dependencies

### Prerequisites
* Python 3.10+ (tested on Python 3.11, 3.12, 3.13)
* Dependencies listed in `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```

> **Note on LightGBM**: `lightgbm` is recommended for optimal training and inference speed. However, if LightGBM is not installed on your system, both the sequential and simultaneous engines include automatic zero-configuration fallbacks to `scikit-learn` (`DecisionTreeRegressor` / `GradientBoostingRegressor`), ensuring the code runs without crashing in any environment.

---

## 2. Running the Engines

### A. Sequential Engine (Checkers)
Reproduces and benchmarks:
* Standard Alpha-Beta (deterministic, full window)
* Plaat et al. (IJCAI 1995) Aspiration NegaScout (baseline)
* Plaat et al. (IJCAI 1995) MTD(f) (headline zero-window driver)
* **Our Adaptive Alpha-Beta**: LightGBM move ranking + Softmax + Zobrist dual-bound Transposition Table (`BoundsTT`) + NegaScout null-window scouting + depth-gating

**Execution Command:**
```bash
cd "sequential games/checkers_project"
python benchmark.py
```
* **Output Artifacts**:
  * `benchmark_report.md`: Detailed tabular analysis of nodes, leaves, cutoffs, effective branching factor (EBF), and search times across 4 board positions (Opening, Early-mid, Midgame, Late-mid) at search depth 8.
  * `checkers_ab_comparison.png`: Comparison charts showing EBF vs. Korf's $\sqrt{b}$ bound and leaf ratios vs. Plaat et al.

---

### B. Simultaneous Engine (Goofspiel)
Evaluates simultaneous-move game trees across $N = 3, 4, 5, 6$:
* Full-matrix Backward Induction (dynamic programming baseline)
* Saffidine et al. (AAAI 2012) SMAB (matrix bounding & weak dominance)
* MTD-style memory-enhanced SMAB
* **Our Enhanced SMAB**: Dense pure-NumPy micro dual simplex (`FastMatrixSolver`) + mirror-symmetric 4-way associative cache (`SmartTT`) + 28-feature joint-action ranker (`JointRanker`) + adaptive narrow probe windows

**Execution Commands:**
```bash
cd "simultaneous games"

# Quick run (N = 3..5, takes ~1-2 minutes):
python main.py --mode quick

# Full run (N = 3..6, takes ~5-10 minutes):
python main.py --mode full
```
* **Output Artifacts**:
  * `results/figures/`: High-resolution comparison plots of expanded nodes, effective branching factor (EBF), and wall-clock execution time.
  * `results/csv/`: Raw per-instance benchmark tables (`benchmark_summary.csv`, `enhanced_vs_existing.csv`).

---

## 3. Directory Layout

```
.
├── README.md                           # This file
├── requirements.txt                    # Project dependencies
├── benchmark_report.md                 # Checkers benchmark report
├── checkers_ab_comparison.png          # Checkers comparison figure
├── sequential games/
│   └── checkers_project/
│       ├── engine.py                   # 8x8 Checkers engine, move generation, eval
│       ├── ranker.py                   # LightGBM move ranker (15 features + fallback)
│       ├── search.py                   # Standard AB & Adaptive AB (BoundsTT, NegaScout)
│       ├── plaat.py                    # Plaat et al. reproduction (Asp-NegaScout, MTD-f)
│       ├── train_data.py               # Self-play training data generator
│       ├── benchmark.py                # Checkers benchmark script
│       └── README.md                   # Sequential domain documentation
└── simultaneous games/
    ├── main.py                         # Simultaneous benchmark driver
    ├── config.py                       # Preset configurations (quick, full, paths)
    ├── goofspiel/
    │   ├── game.py                     # Goofspiel bitmask state & game logic
    │   └── fast_solver.py              # Dense pure-NumPy dual simplex LP solver
    ├── algorithms/
    │   ├── smab.py                     # Saffidine SMAB baseline
    │   ├── smart_tt.py                 # Set-associative mirror-symmetric TT
    │   ├── joint_ranker.py             # 28-feature joint-action ML ranker
    │   └── enhanced_search.py          # Flagship Enhanced SMAB engine
    ├── tests/                          # Unit and integration test suite
    └── results/                        # Generated figures, CSVs, and logs
```

---

## 4. Key Results

### A. Sequential Checkers (Depth 8)
* **Node Reduction**: Evaluates **83.4% fewer nodes** on average vs. Standard Alpha-Beta (up to 94.4% in Late-midgame).
* **Effective Branching Factor (EBF)**: Drops from 3.52 (Standard AB) to **2.75**, approaching Korf's theoretical limit ($\sqrt{b} = 2.25$) and beating Plaat's MTD(f) (2.93) and Asp-NegaScout (2.90).
* **Leaf Evaluations**: Evaluates **27.3% fewer leaf nodes** than Plaat's baseline.
* **Search Time**: Depth-gating (`depth >= 4`) and null-window scouting reduce search time below Plaat's MTD(f) in the Midgame (0.19s vs 0.22s).

![Sequential Checkers Alpha-Beta Comparison](checkers_ab_comparison.png)

### B. Simultaneous Goofspiel ($N = 3..6$)
* **Speedup**: **31x–35x faster** than plain/combined SMAB at $N=6$ (`0.32s` vs `9.81s–11.09s`).
* **State Space**: Reduces visited states by **46%** (`650` vs `1,207`) and evaluated matrix entries by **35%** (`605` vs `935`) relative to Combined SMAB.
* **Practical Viability**: Beats cached exhaustive backward induction (`0.32s` vs `1.02s` at $N=6$), while SmartTT symmetry reuse lowers average EBF from `6.97` (SMAB) to `3.37` right on Saffidine's theoretical bound.

![Existing SMAB-Family vs. Enhanced Search (N=3..6)](simultaneous%20games/results/figures/enhanced_vs_existing.png)

![Ablation of Enhancements at N=6](simultaneous%20games/results/figures/ablation_enhancements.png)

![Simultaneous-Move Goofspiel vs. Saffidine Best Case](simultaneous%20games/results/figures/saffidine_best_case_comparison.png)

---

## 5. References

The following four papers form the primary theoretical and algorithmic foundation of this project:

1. **R. E. Korf**, *"Generalized Game Trees,"* in Proceedings of the 11th International Joint Conference on Artificial Intelligence (IJCAI), 1989, pp. 328–333.
2. **A. Plaat, J. Schaeffer, W. Pijls, and A. de Bruin**, *"Best-First Fixed-Depth Game-Tree Search in Practice,"* in Proceedings of the 14th International Joint Conference on Artificial Intelligence (IJCAI), 1995, pp. 273–279.
3. **R. R. Nair, T. Babu, S. Kishore, K. P. Pavithra, and S. G. Sumana**, *"Improving Alpha-Beta Pruning Efficiency in Chess Engines,"* IEEE, 2025.
4. **A. Saffidine, H. Finnsson, and M. Buro**, *"Alpha-Beta Pruning for Games with Simultaneous Moves,"* in Proceedings of the 26th AAAI Conference on Artificial Intelligence (AAAI), 2012, pp. 556–562.

### Literature Comparison Scorecard

| Research Paper | Problem Domain | Key Benchmark Metric | Our Result vs. Paper | Final Assessment |
|---|---|---|---|---|
| **Richard E. Korf**<br>*(Complexity & EBF, 1989)* | Sequential Domain<br>(Checkers) | Effective Branching Factor vs. $\sqrt{b}$ bound | Checkers avg EBF = `2.75` vs. Korf $\sqrt{b} = 2.25$; beats tree bound in late-mid (`1.94` vs. `2.00`) | **CONFIRMED / BETTER**<br>Graph transpositions beat tree lower bound |
| **Aske Plaat et al.**<br>*(MTD-f & NegaScout, 1995)* | Sequential Domain<br>(Checkers) | Leaf evaluations & search time on Checkers | Evaluates **27.3% fewer** leaves than Asp-NegaScout (`0.727x`); beats MTD(f) time in midgame (`0.19s` vs. `0.22s`) | **SUBSTANTIALLY BETTER**<br>Learned ordering outperforms algorithmic driver |
| **Rekha R. Nair et al.**<br>*(Chess Optimizations, 2025)* | Sequential Domain<br>(Checkers) | TT reuse, dynamic ordering, and adaptive aspiration | Bounded dual-bound `BoundsTT` + LightGBM ordering + **83.4% node reduction** | **STRONGLY VALIDATED**<br>Confirms essential necessity of TT and dynamic ordering |
| **Abdallah Saffidine et al.**<br>*(SMAB Pruning, 2012)* | Simultaneous Domain<br>(Goofspiel) | Wall-clock runtime, LP calls, and best-case bound | **31x faster** than SMAB (`0.32s` vs. `9.81s`); beats tree bound via mirror DAG symmetry (`11` vs. `17` states in late-mid) | **SUBSTANTIALLY BETTER**<br>Solves LP bottleneck; beats dynamic programming |


