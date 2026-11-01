# Goofspiel Search Research Project

Simultaneous-move game-tree search for Goofspiel (N = 3..6 and beyond): exact backward induction, a Saffidine-style simultaneous-move alpha-beta (SMAB), an MTD-style memory-enhanced adaptation, learned action ordering, a combined algorithm, and an **Enhanced** search (smart transposition-table management, joint-action learned ordering, adaptive effort allocation, fast exact matrix solving), benchmarked against clearly labelled baselines. Only the simultaneous-move game is studied.

## Installation

```
pip install -r requirements.txt
```
Python 3.11+. LightGBM is optional; if it is missing the ranker falls back to scikit-learn gradient boosting.

## Execution

```
python main.py --mode quick     # N=3..5, 2 trials
python main.py --mode full      # N=3..6, 3 trials
python main.py --mode tests     # pytest
```
Outputs: `results/figures/*.png`, `results/csv/*.csv`, `results/logs/*.log`, `results/models/ranker.pkl`.

## Game model

Each player holds cards 1..N. Prizes are revealed in a fixed order (default N down to 1; any permutation is configurable). Both players pick a remaining card simultaneously; the higher card wins the prize, equal cards discard it. Terminal utility is Player 1 prize total minus Player 2 prize total.

State = (hand1 bitmask, hand2 bitmask, round index, score difference). Because future play does not depend on the accumulated score, node values are stored as the *future* score difference (relative value), so the score is omitted from hash keys and transposition entries. Terminal relative value is 0; a cell of a payoff matrix is `round_delta + value(child)`. Round index is implied by the hand sizes but is hashed explicitly.

## Algorithms

| Name | Module | Status |
|---|---|---|
| Exhaustive backward induction (cache on/off) | `backward_induction.py` | Exact. Builds the full payoff matrix per state and solves the zero-sum matrix game with an LP (saddle-point shortcut first). |
| SMAB | `smab.py` | Exact. Saffidine-style approximation (see below). |
| Best-first / memory-enhanced SMAB | `best_first.py` | Exact. MTD(f)-style adaptation. |
| SMAB + heuristic ordering | `smab.py` + `common.py` | Exact; ordering only affects cell evaluation order. |
| SMAB + learned ordering | `learned_ranker.py` | Exact; the ranker only orders cells. |
| Combined | `combined_search.py` | Exact. Learned ordering + learned initial guess + TT bounds + MTD-style root loop + dominance pruning. |
| Combined top-k | `combined_search.py` | **Approximate.** Keeps only the top-k predicted actions per player per node. Reported separately with its value error. |
| Combined + fast solver (`combined_fastlp`) | `enhanced_search.py` | Exact. Same algorithm as Combined; only the matrix solver (exact small simplex with HiGHS fallback) and lazy re-solving differ. Isolates implementation speed-up. |
| Enhanced TT (`enhanced_tt`) | `enhanced_search.py`, `smart_tt.py` | Exact. + bounded symmetry-aware TT with replacement policy, best-cell hints, reuse of proven dominance. |
| Enhanced joint (`enhanced_joint`) | + `joint_ranker.py` | Exact. + joint-action learned ordering (pairs of cards, not per-player ranks). |
| Enhanced full (`enhanced_full`) | `enhanced_search.py` | Exact. + adaptive effort allocation (narrow probe windows for low-importance cells). |
| Sequential alpha-beta | `sequential_alpha_beta_baseline.py` | **Reference only, disabled** (`INCLUDE_SEQUENTIAL_REFERENCE = False` in `config.py`): alternating-move model, not equivalent to the simultaneous game. Its Korf/Plaat-style comparisons were removed. |

### SMAB bounds and pruning

Every matrix cell holds a lower and upper bound on its payoff (initially `delta +/- remaining prize sum`, tightened by transposition-table entries and child searches). Because a matrix-game value is monotone in each entry:

* value(lower-bound matrix) is a lower bound and value(upper-bound matrix) is an upper bound on the node value.
* If the lower bound reaches beta the node is cut (fail-high); if the upper bound is at most alpha it is cut (fail-low); if both coincide the node is solved exactly.
* A row is removed when a mixed strategy over other rows has lower-bound payoff at least the row's upper bound in every column (checked with `scipy.optimize.linprog` feasibility, after a cheaper pure-strategy check); columns are handled symmetrically. This is weak dominance, which preserves the game value and yields optimal strategies in the reduced game.
* Child windows come from a Lipschitz argument (a matrix value changes by at most the change of one entry). Windows only affect efficiency, never soundness; a cell searched with a narrow window and left unresolved is re-searched with its full window.

Differences from the published algorithm: this is written from the paper's ideas, not from its pseudocode, so it is labelled "Saffidine-style". The paper's exact per-cell LP thresholds are replaced by Lipschitz estimates, and pure-strategy bounds are used before LP calls.

### MTD-style adaptation

Matrix-game values are real numbers (mixed strategies), so ordinary integer MTD(f) does not apply directly. The adaptation runs repeated windowed SMAB searches at the root with fail-soft bounds, keeping lower/upper bound pairs in the transposition table, and moves the guess like MTD(f). A final full-window pass recovers exact root strategies.

### Enhancements (all exact)

Inspired by the three ideas of *Improving Alpha-Beta Pruning Efficiency in Chess Engines* (I could not retrieve the paper text, so these are adaptations of the described ideas to simultaneous-move matrix nodes, not a transcription):

1. **Better transposition-table management** (`smart_tt.py`)
   * *Bounded set-associative table (4 ways)* with replacement policies `lru`, `depth` (work-preferred) and `smart` (work spent / (1 + age in table turnovers)). Replacement only drops valid bounds, so results stay exact.
   * *Mirror-state symmetry*: V(h1,h2) = -V(h2,h1) in this symmetric zero-sum game; entries are stored once under a canonical orientation with bounds negated on mirrored probes (about half the footprint, extra hits).
   * *Reuse of previous search information*: each entry keeps the joint action that last closed the node (a "TT move" for ordering), the cards proven weakly dominated (dominance is monotone under tightening bounds, so it is reused as is), and a generation stamp refreshed by every MTD pass.
2. **Adaptive search effort** (`EnhancedSMAB`): a cell's first search uses a narrow probe window around its predicted payoff when its predicted importance is low (shallow cut-offs, cheap fail-high/fail-low), while important cells get the full-window exact search. Unresolved cells are always re-searched with their full window, so exactness never depends on the prediction. Weighting priority by interval width (uncertainty) was implemented (`uncertainty_power`) but gave no gain in tuning on training instances, so it defaults to 0.
3. **Joint-action learned ordering** (`joint_ranker.py`): a model scores (own card, opponent card) pairs with features that relate the two cards, predicting equilibrium joint mass (priority) and cell payoff (probe centre). Same leakage rules and instance-level split as the marginal ranker. Predictions for all canonical states of small games are made in one batched call (booked as ranker time).

**Matrix-solving overhead** (`goofspiel/fast_solver.py`): LP solving was ~90% of the old runtime. A tiny dual simplex solves the small matrix games exactly, with a primal/dual certificate and HiGHS fallback; dominance tests become matrix-game values; values are memoised; and the lower/upper bound games are re-solved lazily only when a cell on that side changed (dominance removal leaves both values unchanged).

**Root strategy certification.** At the recorded root pass the enhanced search ignores TT bounds when deciding it is finished, so the root strategies are certified by the matrix itself. (The older SMAB can stop on a TT bound while the matrix is loose; this was hidden by its unbounded table, but surfaced once the table was bounded.)

**Choices measured honestly** (training-split instances only): ordering has limited headroom here because expanded nodes are already close to the number of distinct canonical states; most of the node reduction comes from symmetry and reuse, and most of the time reduction from the solver. The ablation shows each step's contribution (`ablation_enhancements.png`). A search-free shortcut using symmetry/monotonicity bounds was tried and removed: the default root is a symmetric game with value exactly 0, so it made the benchmark trivial. Note for the same reason that the default-instance root value is always 0, so root-strategy optimality, not root value, is the meaningful correctness check.

### Learned ranker

* Target: probability of each card in an optimal mixed strategy of the exact solution of the state (LP vertex solution; equilibria are not unique, which is a limitation).
* Features: card, prize, next prize, hand sums/means, relative rank, counts of cards above the prize, opponent cards beaten, rounds remaining, player flag. No score difference and no solution-derived information.
* Training: exact solutions of small instances. Splits are by prize-order instance; the default descending instance is always held out for testing. `assert_no_leakage` and `check_feature_names` enforce this and are tested.
* A second regressor predicts the state value and supplies the initial guess for the combined algorithm.
* Predictions only order cell evaluation, so exact values do not depend on them.

## Reproducibility

Fixed seed in `config.py` (numpy generators, LightGBM `random_state`, `n_jobs=1`, deterministic mode). Tests check repeated runs give identical values and counters. Wall-clock times vary with hardware.

## Metrics (CSV columns)

Visited states, expanded nodes, matrix entries evaluated/total, pruning counts by reason (`cutoff_high`, `cutoff_low`, `cutoff_tt`, `closed_exact`, `dominated_rows/cols`), LP calls, matrix-solver calls, TT probes/hits, runtime split (matrix solving, dominance LP, ranker inference, other overhead), peak memory (tracemalloc, one extra untimed run per algorithm and N), root value, value error against exact, `root_strategy_optimal` (the returned root strategy guarantees the exact value against the exact root matrix), ranker training time.

## Figures

`results/figures/`: nodes, runtime, joint-action evaluations, pruning percentage, TT hit rate, runtime breakdown, feature importance, node reduction vs exhaustive, runtime speedup vs exhaustive, grouped comparison, growth/branching, and `saffidine_best_case_comparison.png` (2x3 simultaneous-move study against Saffidine's best case), `ablation_enhancements.png`, `enhanced_vs_existing.png`, `tt_replacement_policies.png`, `joint_ranker_quality.png`. Hatched bars/dashed lines mark the approximate top-k variant.

## Generalized game-tree analysis and Saffidine's best case

`growth_and_branching.png` reports empirical visited states and effective branching factor (visited^(1/depth)) versus depth and N, with the Saffidine-style best case as a dotted line. A simultaneous node holds a k x k matrix, so branching is k^2 per round. The best case (`algorithms/saffidine_bounds.py`) follows from the SMAB bounds: a one-sided proof needs one row (or column) of k cells, each needing the same proof one round deeper (L(d) = k L(d-1)); an exact node adds k-1 row and k-1 column proofs around the saddle cell (E(d) = E(d-1) + 2(k-1) L(d-1)). For uniform b this gives 2b^d - 1 leaves versus b^(2d) unpruned. **I derived this from the algorithm's structure and could not check it against the paper's text; verify before quoting.** Korf's formula and the Plaat-style engines are no longer used anywhere.

## Limitations

* With caching, Goofspiel has only C(2N, N) distinct states, so exhaustive cached backward induction is very fast; SMAB and the learned variants reduce nodes and matrix entries but pay LP and ranker overhead and are often slower in wall-clock time in pure Python. Results are reported as measured.
* The ranker target is one of possibly many equilibria.
* The Saffidine-style implementation and best case are written from the algorithm's ideas; I did not have the paper text. Likewise the enhancement paper's text was unavailable, so the three techniques are adapted from their description.
* The fast solver changes implementation speed, not algorithm; `combined_fastlp` separates that effect, and hardware-independent counters (visited states, entries, solves) carry the algorithmic comparison.
* Wall-clock times vary with hardware; the joint ranker's benefit is small in node terms (see ablation).
* Plots show only recorded data from the preset that was run.

## Faithful vs adapted vs novel

* Faithful: exact simultaneous-move backward induction with LP matrix solving; sound dominance-by-LP-feasibility idea; fail-soft alpha-beta, Asp-NegaScout and MTD(f) in the sequential model.
* Adapted: SMAB bounds/windows (approximation), MTD(f)-style real-valued bound search for matrix nodes, Zobrist-keyed bound-typed transposition table with relative values.
* Novel combinations: learned cell ordering inside SMAB, learned MTD initial guess, combined algorithm, top-k approximate variant.

## Measured highlights (full preset, this environment)

Mean over 3 prize-order instances x 3 trials, N=6 (`results/csv/benchmark_summary.csv`, `enhanced_vs_existing.csv`). All exact algorithms matched the exhaustive root value (max error 3e-15) and every enhanced run returned certified-optimal root strategies.

| | Existing Combined | Enhanced (full) | Change |
|---|---|---|---|
| Visited states | 1207 | 650 | -46% |
| Matrix entries evaluated | 935 | 605 | -35% |
| Matrix-game solves | 4143 | 2055 | -50% |
| LP / simplex solves | 6502 | 1189 | -82% |
| Runtime per solve | 11.1 s | 0.32 s | 35x faster |

* Versus plain SMAB (9.8 s): -41% states, -37% entries, 31x faster. Enhanced is also ~3.2x faster than cached exhaustive BI (1.02 s) at N=6, which none of the earlier SMAB variants were.
* Where the gain comes from (ablation, `ablation_enhancements.png`): the fast solver alone gives ~12x in time with identical node counts (`combined_fastlp`, 0.95 s); symmetry-aware TT cuts visited states 1207 -> 717 and entries 935 -> 572; joint ordering does **not** reduce node counts by itself here (761 visited, 610 entries; held-out joint ranking beats the marginal product, e.g. 0.57 vs 0.50 of equilibrium mass in the top quarter of cells at N=6, but ordering has little headroom because nodes are already near the number of distinct states) yet cuts ranker time via batched inference; adaptive probe windows then bring visited states to 650.
* TT replacement (`tt_replacement_policies.png`): at tight budgets both work-aware policies beat LRU (e.g. 50% budget: 1453 work-preferred / 1662 smart / 2022 LRU visited states); work-preferred is as good or slightly better than my "smart" work-with-aging score, and at >=75% budget the three are equal. Associativity (4 ways) mattered more than the policy.
* Against Saffidine's best case (`saffidine_best_case_comparison.png`, N=6, depth <= 4, mean over positions): tree-only SMAB variants visit 16-25x the best-case count; the enhanced engine with TT reuse is at 1.04x because transpositions are reused rather than re-searched.
* Memory: the enhanced search uses more peak memory (~1.5 MB vs ~0.19 MB for plain SMAB at N=6) because of the batched ranker caches; its TT itself holds about half the entries of the old table.
