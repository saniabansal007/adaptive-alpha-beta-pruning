### 15 features used for training:
capture flag, king status, promotion, material/king differential, opponent mobility, destination-square region and centrality, capture exposure, move direction, a history-heuristic score, and static-eval deltas — all categoricals numerically encoded

## The working
1. First of all, the lightweight ranker is trained on the above mentioned 15 features. It is basically a LightGBM model in which decision trees are trained sequentially. One tree is trained first and then other trees are trained to improve the output of the previous one.
2. These raw scores are then converted to confidence values using the **softmax** activation function.
3. The moves are then ordered according to the confidence level values and alpha beta pruning search algorithm is run.
4. Effective branching is reduced as a result.

**NOTE**: 
1. The transposition tables are used to store the states 
2. Aspiration window


**As per the Korf's analysis, the best case branching factor is given by:**
F(d)= F(d-1)+(b-1)*F(d-2). 
$$
F(d) = \Theta\left(\left(\frac{1 + \sqrt{4b-3}}{2}\right)^d\right)
$$
For large b, this branching factor is approximately $$\sqrt{b}$$




## Plaat et al. (IJCAI 1995) comparison
`plaat.py` re-implements the two algorithms of *Best-First Fixed-Depth Game-Tree Search in Practice* (Plaat, Schaeffer, Pijls, de Bruin, IJCAI 1995 [27]) on this engine: **Aspiration NegaScout** (their baseline) and **MTD(f)** (their headline algorithm), both with a bounds-per-entry transposition table, TT-move-first and the engine's plain move order. `benchmark.py` runs them next to the standard and adaptive engines and plots all of them in the same figure together with Korf's (IJCAI 1989 [29]) `sqrt(b)` bound. The figure also shows Plaat's own metric (leaf nodes relative to Aspiration NegaScout, with their published "at least 5% fewer" line).

## Speed optimisations (results unchanged)
All changes keep node counts, cutoffs, TT hits, re-searches and scores identical to the previous version:
1. opponent replies generated once per move (`opp_reply_count` + `exposes_to_capture`) and handed to the child node
2. `before_eval` computed once per node
3. one legal-move generation per node (no `game_over()` + `generate_moves()` double work); faster `generate_moves` with identical output order
4. TT move searched before the learned ranking; ranking is skipped entirely when it already causes a cutoff (history features are snapshotted so the ordering is bit-identical)
5. per-search cache of feature rows / legal moves (iterative deepening revisits positions); O(1) history maximum
6. LightGBM prediction with `num_threads=1` for the tiny per-node batches and zero-overhead native batch prediction
7. NegaScout null-window scouting (`[-alpha - 1, -alpha]`) for non-first moves, failing low immediately on inferior moves
8. Dual-bound `BoundsTT` storing `(depth, lower, upper, best_move)` per position and tightening alpha/beta on cache hits
9. Depth-gating (`depth >= 4`) spending ML ranking only at upper plies where branch cutoffs save thousands of nodes
