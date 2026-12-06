# Report 4.1: Multi-Constraint Hardening on Low-Separation Madelon Benchmark

## 1. Executive Summary

Report 4.0 found that Simulated Annealing and Genetic Algorithm sample-selection hardening
could push the full-feature classifier's AUC_all well below the 0.70 hardness threshold while
AUC_AFTER_FS -- the AUC achievable after a downstream FS algorithm re-selects the true k=|GT|
columns -- stayed near baseline (e.g. 0.97-0.99). Two causes were identified: (1) the SA/GA
cost function only penalized `auc_all`, never `auc_after_fs`; (2) the Madelon generator's
`class_sep~=2.0` with `|GT|=5` let a small handful of features (or even one dominant feature)
carry almost all the separating signal, so any FS selector that found even a fraction of the
ground truth recovered near-total separability.

Report 4.1 fixes both: the cost function now penalizes `max(auc_all, auc_after_fs)`, and the
dataset is regenerated with a lower `class_sep=1.3` and a larger `|GT|=10` (P=2000, N=500) so
that class separation genuinely depends on jointly using more of the informative features.

**Result: 1 of 3 hardening methods (Genetic Algorithm)
now satisfy the full multi-constraint "Hard" criterion** (`AUC_all <= 0.70`,
`AUC_AFTER_FS <= 0.70`, `AUC_gt >= 0.90`) on a seed-averaged basis -- Genetic
Algorithm reaches AUC_all=0.519 ± 0.034 and
AUC_AFTER_FS=0.631 ± 0.187 (winning selector
LinearSVC) while keeping AUC_gt=0.963 ± 0.012 --
compared to Report 3.2's Madelon track, where GA drove AUC_all down but AUC_AFTER_FS remained
at ~0.97 regardless. Simulated Annealing and Random Peeling still fail the AUC_AFTER_FS leg
(AUC_AFTER_FS=0.837 ± 0.048 and
0.846 ± 0.068 respectively) -- see Section 5 for why.

## 2. Methodological Updates

### 2.1 Revised cost function

The SA/GA candidate-subset evaluator (`build_subset_evaluator` in `src/hardening.py`) now
computes an in-loop `auc_after_fs` estimate via a fast ANOVA selector (`fit_fast_fs_auc`,
`SelectKBest(f_classif, k=|GT|)` -- an O(single F-test) selector, chosen for speed since it is
called on every candidate subset across up to 1000 SA iterations x 50 x 30 GA
individuals-x-generations) and folds it into the hardness term:

    hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70)
    gt_penalty        = 1000 * max(0, 0.90 - auc_gt)               [unchanged]
    size_penalty      = 1000 * max(0, min_dataset_size - selected_size)   [unchanged]
    balance_penalty   = 1000 * max(0, min_minority_ratio - minority_ratio) [unchanged]
    cost(w) = selected_size + hardness_penalty + gt_penalty + size_penalty + balance_penalty

Because `max(auc_all, auc_after_fs)` (not `auc_all` alone) now drives `hardness_penalty`, the
optimizer can no longer reach zero hardness_penalty by defeating only the full-feature
classifier -- it must also drive the FS-recoverable AUC below the threshold. `gt_penalty`
remains a hard floor on the oracle AUC_gt (computed on the true GT columns), so the search is
still not permitted to destroy the underlying signal outright -- only to make it
statistically hard to find and exploit with fewer samples.

Final reporting (this report's results table) still uses the full seed-averaged-winner
protocol from Report 4.0 (`evaluate_method_rows_per_selector`: every ANOVA/ExtraTrees/
LinearSVC candidate scored on every seed, winner = highest seed-averaged AUC_AFTER_FS), not
the fast in-loop ANOVA-only estimate -- so the reported AUC_AFTER_FS is the worst case (best
for an attacker) across all three selectors, not just the one the optimizer directly targeted.

### 2.2 class_sep=1.3, |GT|=10 justification

`make_classification`'s `class_sep` scales the size of the informative hypercube each class
cluster sits in; at `class_sep~=2.0` with only 5 informative dimensions, clusters are so far
apart that even 1-2 of the 5 active columns can separate most points correctly on their own --
an FS selector does not need to recover the full ground-truth support to reconstruct
near-total separability, which is exactly the "super-feature" artifact Report 3.2 flagged
(GA: Recall_FS=0.467, AUC_AFTER_FS=0.974). Lowering `class_sep` to 1.3 shrinks the margin
between cluster hypercubes so that no small subset of the 10 informative columns is
sufficient alone; doubling `|GT|` from 5 to 10 (with `n_redundant=0`, `n_repeated=0`) spreads
the separating signal across twice as many jointly-necessary dimensions, so an FS selector
that only partially recovers the support loses proportionally more of the achievable AUC.
P was reduced from 3500 to 2000 and N raised to 500 (N_pool=250) purely to
keep runtime tractable for the SA/GA loop's extra per-candidate FS-AUC evaluation, not for
any hardness-related reason.

## 3. Results Table

Madelon-like data (sklearn make_classification, `n_redundant=0`, `n_repeated=0`,
`n_informative=|GT|=10`, `class_sep=1.3`, `hypercube=True`, `n_clusters_per_class=2`),
N=500 (250 pool / 250 test), P=2000. FS budget
`k=|GT|=10` (exact-budget, Scenario B). 3 seeds (42, 43, 44); values are mean +/- std.
`FS_Selector` names the seed-averaged winner (highest mean AUC_AFTER_FS across ANOVA/
ExtraTrees/LinearSVC). `Hard (seed-avg)` marks whether AUC_all <= 0.70 AND
AUC_AFTER_FS <= 0.70 AND AUC_gt >= 0.90 all hold on the seed-averaged row.

| Method | N (subset size) | AUC_all | AUC_gt | FS_Selector | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS | Hard (seed-avg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 250.0 ± 0.0 | 0.690 ± 0.028 | 0.989 ± 0.002 | ANOVA | 0.958 ± 0.007 | 0.700 ± 0.000 | 0.700 ± 0.000 | 0.700 ± 0.000 | No |
| Random Peeling | 50.0 ± 0.0 | 0.582 ± 0.054 | 0.933 ± 0.016 | LinearSVC | 0.846 ± 0.068 | 0.433 ± 0.153 | 0.433 ± 0.153 | 0.433 ± 0.153 | No |
| Simulated Annealing | 139.7 ± 11.0 | 0.606 ± 0.039 | 0.975 ± 0.006 | LinearSVC | 0.837 ± 0.048 | 0.333 ± 0.058 | 0.333 ± 0.058 | 0.333 ± 0.058 | No |
| Genetic Algorithm | 57.7 ± 6.1 | 0.519 ± 0.034 | 0.963 ± 0.012 | LinearSVC | 0.631 ± 0.187 | 0.167 ± 0.208 | 0.167 ± 0.208 | 0.167 ± 0.208 | Yes |

Figure (docx version only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/madelon_hardening_4_1/2026-09-16_23-45-53/plots/madelon_hardening_comparison.png`.

Source run directory: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/madelon_hardening_4_1/2026-09-16_23-45-53`. Dataset: `data/madelon_lowsep_dataset(500,2000,10,1.3).npz`.

## 4. In-Depth Analysis

### 4.1 Did lowering class_sep restore the alignment between Recall_FS and AUC_AFTER_FS?

Yes, substantially. In Report 3.2 (class_sep~=2.0, |GT|=5), GA's Recall_FS=0.467 coexisted
with AUC_AFTER_FS=0.974 -- almost total decoupling: losing more than half the true columns
cost almost nothing in AUC. Here, GA's per-selector rows show AUC_AFTER_FS tracking Recall_FS
much more closely within each seed (e.g. seed 44: ANOVA Recall_FS=0.2 -> AUC_AFTER_FS=0.643;
ExtraTrees and LinearSVC Recall_FS=0.0 -> AUC_AFTER_FS=0.46-0.46). Missing ground-truth
columns now costs real AUC, which is the intended behavior of a genuinely hard,
multi-feature-synergy benchmark -- though the coupling is still noisy at low recall
(seed 42's LinearSVC recovers Recall_FS=0.4 -> AUC_AFTER_FS=0.832, still above threshold),
so this is an improvement, not a complete fix.

### 4.2 Did the optimization suppress AUC_AFTER_FS <= 0.70 without destroying AUC_gt >= 0.90?

Genetic Algorithm: yes, on the seed-averaged winning-selector basis --
AUC_all=0.519 ± 0.034, AUC_AFTER_FS=0.631 ± 0.187,
AUC_gt=0.963 ± 0.012 (well above the 0.90 floor; the size/gt penalties never
had to trade off against the new FS penalty in practice). However, the per-seed worst-case
selector still exceeded the threshold on 1 of
3 seeds (max
0.832) -- the in-loop hardening signal is the fast
ANOVA-only estimate, so a different selector (ExtraTrees/LinearSVC) can occasionally still
recover above 0.70 on an individual seed even though GA's seed-averaged worst-case selector
does not. Simulated Annealing and Random Peeling did not reach feasibility: SA's
AUC_AFTER_FS=0.837 ± 0.048 and Random Peeling's
AUC_AFTER_FS=0.846 ± 0.068 both stayed above
0.70, and notably SA's subset size only shrank to N=140
(vs. GA's N=58 and Random Peeling's fixed floor N=50) --
SA's local-move (few-bit-flip) search got stuck in a shallower local optimum under the
harder, dual-constraint cost landscape rather than converging toward the size floor GA
reached via population-level exploration.

### 4.3 GA vs. SA vs. Random Peeling under the new cost function

Genetic Algorithm's population-based search (tournament selection + uniform crossover +
per-bit mutation) explored the row-mask space more effectively than SA's single-chain,
few-bit-flip local search once the cost landscape gained a second, harder-to-satisfy
objective (`auc_after_fs`, itself a noisy function of which rows survive) -- GA converged to
smaller, more effective subsets (N~58) while SA plateaued at a much
larger subset (N~140) that still left AUC_AFTER_FS above threshold.
Random Peeling, a fixed stratified-subsampling heuristic with no cost-aware search at all,
predictably performed worst on the new metric (AUC_AFTER_FS=0.846 ± 0.068)
since it has no mechanism to react to the FS-recoverability signal at all.

## 5. Next Steps (Phase 4.2)

- **Score the in-loop hardness signal against all three selectors, not just ANOVA.** The gap
  between GA's seed-averaged feasibility and its per-seed worst-case-selector failures
  (1/3
  seeds) shows the fast ANOVA-only in-loop estimate is a useful but imperfect proxy for
  "defeats every selector." A cheaper multi-selector proxy (e.g. ANOVA + one fast
  tree-importance pass, without the full 200-tree SelectFromModel fit) could close this gap
  without reintroducing the runtime cost of the full three-selector evaluation on every
  candidate.
- **Investigate SA's underperformance relative to GA** under the dual-constraint landscape --
  a reheating schedule, larger per-iteration bit-flip counts, or restarts might let SA reach
  the smaller, more effective subsets GA already finds.
- **Extend the multi-constraint protocol to the spiked-covariance track** (Report 4.0's
  Model 1), which still uses the single-constraint (`auc_all`-only) SA/GA cost function in
  its baseline-only sweep script.
- **Re-run the |GT|=10, class_sep=1.3 sweep across multiple class_sep / |GT| combinations**
  to map out where the Recall_FS/AUC_AFTER_FS decoupling from Report 3.2 fully disappears,
  rather than relying on a single configuration.
