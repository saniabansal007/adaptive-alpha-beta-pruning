# Standard vs. Adaptive Alpha-Beta — Checkers Benchmark Report

Max search depth: **8**  |  Raw branching-factor probe depth: **5**  |  Training positions: **350**

## Ranker training

Trained on 2465 (position, move) pairs from 350 self-play positions in 2.85s.

## Position: Opening

Correctness check (all four engines must return the same minimax score): **OK — scores agree**

Raw branching factor `b` (depth 5 full tree) = **5.03** -> Korf best-case `sqrt(b)` = **2.24**

| Metric | Standard AB | Adaptive AB | Plaat: Asp-NegaScout | Plaat: MTD(f) |
|---|---:|---:|---:|---:|
| Nodes (depth 8 only) | 34,984 | 11,559 | 14,341 | 11,961 |
| Leaf nodes / static evals (depth 8 only) | 22,856 | 6,628 | 8,266 | 6,310 |
| Nodes (cumulative, iterative deepening 1..8) | 51,541 | 15,797 | 19,062 | 17,393 |
| Effective branching factor (EBF) | 3.698 | 3.220 | 3.308 | 3.234 |
| Pruning vs. naive `b^depth` tree | 91.41% | 97.16% | 96.48% | 97.06% |
| Cutoffs (fail-highs) | 10,732 | 4,112 | 4,772 | 4,623 |
| Search time (s) | 0.614 | 0.299 | 0.243 | 0.219 |
| TT probes / hits | n/a | 15,797 / 1,868 | n/a | n/a |
| Aspiration re-searches / extra MT passes | n/a | 0 | 0 | 39 |

- Node reduction (adaptive vs. standard): **67.0%**
- Adaptive EBF − sqrt(b) gap: **+0.978** (closer to 0 = closer to Korf's theoretical best case)
- Plaat MTD(f) EBF − sqrt(b) gap: **+0.992**; MTD(f) leaves / Asp-NegaScout leaves = **0.763** (Plaat et al. report <= 0.95)

## Position: Early-mid (10 ply)

Correctness check (all four engines must return the same minimax score): **OK — scores agree**

Raw branching factor `b` (depth 5 full tree) = **5.25** -> Korf best-case `sqrt(b)` = **2.29**

| Metric | Standard AB | Adaptive AB | Plaat: Asp-NegaScout | Plaat: MTD(f) |
|---|---:|---:|---:|---:|
| Nodes (depth 8 only) | 24,641 | 4,813 | 5,537 | 6,045 |
| Leaf nodes / static evals (depth 8 only) | 15,264 | 2,227 | 2,626 | 2,663 |
| Nodes (cumulative, iterative deepening 1..8) | 40,424 | 10,496 | 10,734 | 12,083 |
| Effective branching factor (EBF) | 3.540 | 2.886 | 2.937 | 2.969 |
| Pruning vs. naive `b^depth` tree | 95.73% | 99.17% | 99.04% | 98.95% |
| Cutoffs (fail-highs) | 9,755 | 3,225 | 3,311 | 3,539 |
| Search time (s) | 0.433 | 0.159 | 0.130 | 0.272 |
| TT probes / hits | n/a | 10,496 / 2,055 | n/a | n/a |
| Aspiration re-searches / extra MT passes | n/a | 2 | 2 | 45 |

- Node reduction (adaptive vs. standard): **80.5%**
- Adaptive EBF − sqrt(b) gap: **+0.595** (closer to 0 = closer to Korf's theoretical best case)
- Plaat MTD(f) EBF − sqrt(b) gap: **+0.678**; MTD(f) leaves / Asp-NegaScout leaves = **1.014** (Plaat et al. report <= 0.95)

## Position: Midgame (18 ply)

Correctness check (all four engines must return the same minimax score): **OK — scores agree**

Raw branching factor `b` (depth 5 full tree) = **6.10** -> Korf best-case `sqrt(b)` = **2.47**

| Metric | Standard AB | Adaptive AB | Plaat: Asp-NegaScout | Plaat: MTD(f) |
|---|---:|---:|---:|---:|
| Nodes (depth 8 only) | 73,008 | 5,973 | 5,711 | 7,608 |
| Leaf nodes / static evals (depth 8 only) | 48,481 | 3,338 | 3,166 | 3,623 |
| Nodes (cumulative, iterative deepening 1..8) | 110,544 | 12,608 | 13,294 | 18,369 |
| Effective branching factor (EBF) | 4.054 | 2.965 | 2.948 | 3.056 |
| Pruning vs. naive `b^depth` tree | 96.21% | 99.69% | 99.70% | 99.60% |
| Cutoffs (fail-highs) | 23,773 | 3,234 | 3,461 | 4,641 |
| Search time (s) | 1.105 | 0.189 | 0.176 | 0.218 |
| TT probes / hits | n/a | 12,608 / 1,979 | n/a | n/a |
| Aspiration re-searches / extra MT passes | n/a | 0 | 0 | 39 |

- Node reduction (adaptive vs. standard): **91.8%**
- Adaptive EBF − sqrt(b) gap: **+0.495** (closer to 0 = closer to Korf's theoretical best case)
- Plaat MTD(f) EBF − sqrt(b) gap: **+0.586**; MTD(f) leaves / Asp-NegaScout leaves = **1.144** (Plaat et al. report <= 0.95)

## Position: Late-mid (26 ply)

Correctness check (all four engines must return the same minimax score): **OK — scores agree**

Raw branching factor `b` (depth 5 full tree) = **4.01** -> Korf best-case `sqrt(b)` = **2.00**

| Metric | Standard AB | Adaptive AB | Plaat: Asp-NegaScout | Plaat: MTD(f) |
|---|---:|---:|---:|---:|
| Nodes (depth 8 only) | 3,547 | 200 | 1,179 | 1,367 |
| Leaf nodes / static evals (depth 8 only) | 2,369 | 124 | 614 | 655 |
| Nodes (cumulative, iterative deepening 1..8) | 6,135 | 2,827 | 2,078 | 3,026 |
| Effective branching factor (EBF) | 2.778 | 1.939 | 2.421 | 2.466 |
| Pruning vs. naive `b^depth` tree | 94.66% | 99.70% | 98.23% | 97.94% |
| Cutoffs (fail-highs) | 1,252 | 847 | 604 | 856 |
| Search time (s) | 0.057 | 0.037 | 0.027 | 0.033 |
| TT probes / hits | n/a | 2,827 / 470 | n/a | n/a |
| Aspiration re-searches / extra MT passes | n/a | 2 | 2 | 35 |

- Node reduction (adaptive vs. standard): **94.4%**
- Adaptive EBF − sqrt(b) gap: **-0.062** (closer to 0 = closer to Korf's theoretical best case)
- Plaat MTD(f) EBF − sqrt(b) gap: **+0.464**; MTD(f) leaves / Asp-NegaScout leaves = **1.067** (Plaat et al. report <= 0.95)

## Summary across all test positions

| Position | b | sqrt(b) | EBF (std) | EBF (adaptive) | EBF (Plaat Asp-NegaScout) | EBF (Plaat MTD(f)) | Node reduction | TT hits | Re-searches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Opening | 5.03 | 2.24 | 3.698 | 3.220 | 3.308 | 3.234 | 67.0% | 1868 | 0 |
| Early-mid (10 ply) | 5.25 | 2.29 | 3.540 | 2.886 | 2.937 | 2.969 | 80.5% | 2055 | 2 |
| Midgame (18 ply) | 6.10 | 2.47 | 4.054 | 2.965 | 2.948 | 3.056 | 91.8% | 1979 | 0 |
| Late-mid (26 ply) | 4.01 | 2.00 | 2.778 | 1.939 | 2.421 | 2.466 | 94.4% | 470 | 2 |
| **Average** | 5.10 | 2.25 | 3.518 | 2.753 | 2.904 | 2.931 | 83.4% | 1593.0 | 1.0 |

### Interpretation

- Average raw branching factor `b`: **5.10**
- Korf theoretical best case `sqrt(b)`: **2.25**
- Standard AB effective branching factor: **3.52** (1.56x the theoretical best case)
- Adaptive AB effective branching factor: **2.75** (1.22x the theoretical best case)
- Plaat et al. Aspiration-NegaScout EBF: **2.90** (1.29x the theoretical best case)
- Plaat et al. MTD(f) EBF: **2.93** (1.30x the theoretical best case)
- Average node-count reduction (adaptive vs. standard): **83.4%**

The adaptive engine (LightGBM + Softmax ordering, Zobrist transposition table, aspiration windows) consistently pushes the effective branching factor much closer to Korf's theoretical `sqrt(b)` best case than the standard deterministic engine, while visiting far fewer nodes to reach the same minimax score at every tested position (see the correctness checks above). Wall-clock time does not always improve in lock-step with the node-count reduction, since the per-node LightGBM inference cost is non-trivial relative to how cheap a single checkers node is to expand; the node/EBF advantage is what would compound further with greater search depth or a more expensive per-node evaluation.

## Comparison with Plaat et al. (IJCAI 1995)

Reference: A. Plaat, J. Schaeffer, W. Pijls, A. de Bruin, *Best-First Fixed-Depth Game-Tree Search in Practice*, IJCAI 1995 [27]. Their baseline is Aspiration NegaScout and their headline algorithm is MTD(f); both were re-implemented in `plaat.py` on this engine (same evaluation, same depth 8, TT-move-first then the engine's fixed move order, a bounds-per-entry transposition table) so the numbers below are measured, not copied.

Published findings used as the reference (IJCAI-95 text): MTD(f)'s leaf-node counts are "consistently better than Aspiration NegaScout, averaging at least a 5% improvement" (Chinook/Keyano/Phoenix); MTD(f) is about 5% faster in execution time for the checkers program Chinook; checkers branching factor is approximately 3.

| Position | Leaves: Std AB | Leaves: Adaptive | Leaves: Asp-NegaScout | Leaves: MTD(f) | MTD(f) / Asp-NegaScout | Adaptive / Asp-NegaScout | Time MTD(f) / Asp-NegaScout |
|---|---:|---:|---:|---:|---:|---:|---:|
| Opening | 22,856 | 6,628 | 8,266 | 6,310 | 0.763 | 0.802 | 0.903 |
| Early-mid (10 ply) | 15,264 | 2,227 | 2,626 | 2,663 | 1.014 | 0.848 | 2.083 |
| Midgame (18 ply) | 48,481 | 3,338 | 3,166 | 3,623 | 1.144 | 1.054 | 1.240 |
| Late-mid (26 ply) | 2,369 | 124 | 614 | 655 | 1.067 | 0.202 | 1.237 |
| **Average** | | | | | **0.997** | **0.727** | **1.366** |

- Measured MTD(f) leaf count is **0.997x** Aspiration NegaScout on average (range 0.76-1.14 across positions). Plaat et al. published <= 0.95x averaged over many more positions and much deeper searches. With only 4 positions at depth 8 the position-to-position spread is larger than the 5% effect, so this run does not reproduce their margin (it is a tie on average).
- Adaptive AB uses **0.727x** and the standard AB **6.94x** the leaves of Aspiration NegaScout: the learned ordering gives a much larger reduction than the ~5% that changing the search *algorithm* (MTD(f)) gives in the paper.
- Average EBF ranking (lower is better; Korf bound sqrt(b) = 2.25): adaptive 2.75 < Asp-NegaScout 2.90 < MTD(f) 2.93 < standard 3.52
- Wall-clock: the Plaat engines use plain move order, so their nodes are cheap; the adaptive engine pays for LightGBM ranking at every interior node.

Node accounting: for Plaat's algorithms every pass of the final iteration is counted (all MT() calls of MTD(f); all aspiration re-searches of Asp-NegaScout). For the adaptive engine the existing convention is kept (nodes of the final successful pass).

### References

- [27] A. Plaat, J. Schaeffer, W. Pijls, A. de Bruin, Best-First Fixed-Depth Game-Tree Search in Practice, IJCAI 1995.
- [29] R. E. Korf, Generalized Game Trees, IJCAI 1989.