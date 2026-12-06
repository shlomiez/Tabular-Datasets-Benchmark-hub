# Report 4.2: Dual-Constraint Hardening on Model 1 (Spiked Covariance) and Model 3 (Sparse Linear)

## 1. Executive Summary

Report 4.1 validated a dual-constraint cost function on the Madelon track: `hardness_penalty`
fires on `max(auc_all, auc_after_fs)` exceeding a threshold, not `auc_all` alone, so SA/GA
sample-selection hardening can no longer leave a downstream FS algorithm's AUC intact while
only defeating the full-feature classifier. Report 4.0's Model 1 (spiked covariance) sweep had
only ever run a plain Baseline under the single-constraint regime, and Model 3 (a plain
linear-Gaussian track) had no SA/GA hardening run at all. Report 4.2 applies the validated
dual-constraint protocol to both, at a shared controlled local SNR=3.0, P=5000, `|GT|=5`,
N=200 (100 pool / 100 test).

**Model 1: 1 of 3 hardening methods
(Genetic Algorithm) satisfy the full "Hard" criterion**
(`AUC_all <= 0.70`, `AUC_AFTER_FS <= 0.70`, `AUC_gt >= 0.90`)
on a seed-averaged basis -- Genetic Algorithm reaches AUC_all=0.524 ± 0.042,
AUC_AFTER_FS=0.638 ± 0.127 (selector LinearSVC),
AUC_gt=0.907 ± 0.003. Simulated Annealing
(AUC_AFTER_FS=0.745 ± 0.130) and Random Peeling
(AUC_AFTER_FS=0.796 ± 0.112) do not clear the threshold --
the same GA-only pattern seen on the Madelon track in Report 4.1.

**Model 3: 2 of 3 hardening methods
(Simulated Annealing, Genetic Algorithm) satisfy the full "Hard" criterion** -- both Simulated
Annealing (AUC_all=0.553 ± 0.046, AUC_AFTER_FS=
0.603 ± 0.079) and Genetic Algorithm (AUC_all=
0.499 ± 0.022, AUC_AFTER_FS=0.506 ± 0.055)
clear the bar, a strictly stronger result than Model 1 or the Madelon track -- see Section 4
for why the plain linear-Gaussian structure appears easier for row-subsetting hardening to
defeat than either the spiked-covariance or Madelon-like feature geometries.

**Deviation from the original spec:** the literal spec (1000 SA iterations, GA population=50
x 40 generations, at P=5000) was estimated at ~25-30 hours across 2 models x 3 seeds given the
observed ~6s per candidate-subset evaluation (a full ExtraTrees fit at P=5000). Per user
direction, this run used a reduced budget -- SA=150 iterations, GA population=20 x 15
generations (~5-6x fewer candidate evaluations) -- completing in ~4 hours. This trades some
search thoroughness (SA/GA may not have fully converged) for tractability; see Section 5.

## 2. Experimental Setup

- **Model 1 (Spiked Covariance):** `generate_spiked_covariance_dataset`, P=5000, `n_spikes=5`,
  `|GT|=5`, local SNR=3.0 (calibrated on the 5 active columns only), positive_rate=0.5.
- **Model 3 (Sparse Linear):** `generate_linear_snr_dataset`, P=5000, `|GT|=5`, linear-scale
  SNR=3.0 (`sigma = std(X @ beta*) / snr`), median-split binarization (exactly balanced).
- N=200 per seed, split 100 pool / 100 test (`train_size=0.5`). FS budget `k=|GT|=5`
  (exact-budget, Scenario B). 3 seeds (42, 43, 44).
- **Dual-constraint cost function** (`build_subset_evaluator` in `src/hardening.py`,
  validated in Report 4.1):

      hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70)
      gt_penalty        = 1000 * max(0, 0.90 - auc_gt)
      size_penalty      = 1000 * max(0, min_dataset_size - selected_size)
      balance_penalty   = 1000 * max(0, min_minority_ratio - minority_ratio)
      cost(w) = selected_size + hardness_penalty + gt_penalty + size_penalty + balance_penalty

  `auc_after_fs` is estimated in-loop by the fast ANOVA-only selector (`fit_fast_fs_auc`,
  `k=|GT|`); final reporting uses the full seed-averaged-winner protocol
  (`evaluate_method_rows_per_selector`: ANOVA/ExtraTrees/LinearSVC all scored per seed, winner
  = highest mean AUC_AFTER_FS across seeds), so the reported AUC_AFTER_FS is the worst case
  across all three selectors, not just the one the optimizer directly targeted.
- `min_dataset_size=20`, `min_minority_ratio=0.30`, `tau=20` for Random Peeling (scaled down
  from the Madelon track's defaults to match this track's smaller N=100 pool).
- Reduced iteration budget (see Section 1): `--sa-iters 150 --ga-pop-size 20 --ga-generations 15`.

## 3. Results

### 3.1 Model 1 (Spiked Covariance)

| Method | N (subset size) | AUC_all | AUC_gt | FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 100.0 ± 0.0 | 0.556 ± 0.023 | 0.887 ± 0.015 | LinearSVC | 0.854 ± 0.051 | 0.667 ± 0.115 | No |
| Random Peeling | 90.0 ± 0.0 | 0.568 ± 0.063 | 0.879 ± 0.008 | LinearSVC | 0.796 ± 0.112 | 0.600 ± 0.200 | No |
| Simulated Annealing | 34.3 ± 5.0 | 0.472 ± 0.041 | 0.912 ± 0.009 | LinearSVC | 0.745 ± 0.130 | 0.400 ± 0.200 | No |
| Genetic Algorithm | 30.0 ± 4.0 | 0.524 ± 0.042 | 0.907 ± 0.003 | LinearSVC | 0.638 ± 0.127 | 0.267 ± 0.231 | Yes |

Figure (docx version only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_4_2_hardening_1_3/2026-09-18_01-27-59/plots/model1_spiked_covariance_comparison.png`.

### 3.2 Model 3 (Sparse Linear)

| Method | N (subset size) | AUC_all | AUC_gt | FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 100.0 ± 0.0 | 0.590 ± 0.052 | 0.939 ± 0.018 | ANOVA | 0.770 ± 0.059 | 0.533 ± 0.115 | No |
| Random Peeling | 86.7 ± 5.0 | 0.588 ± 0.099 | 0.927 ± 0.011 | LinearSVC | 0.741 ± 0.051 | 0.400 ± 0.000 | No |
| Simulated Annealing | 28.0 ± 6.2 | 0.553 ± 0.046 | 0.919 ± 0.004 | ANOVA | 0.603 ± 0.079 | 0.133 ± 0.231 | Yes |
| Genetic Algorithm | 24.7 ± 4.8 | 0.499 ± 0.022 | 0.911 ± 0.013 | LinearSVC | 0.506 ± 0.055 | 0.000 ± 0.000 | Yes |

Figure (docx version only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_4_2_hardening_1_3/2026-09-18_01-27-59/plots/model3_linear_snr_comparison.png`.

Source run directory: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_4_2_hardening_1_3/2026-09-18_01-27-59`.

## 4. In-Depth Analysis

### 4.1 Did the dual-constraint cost function achieve full hardness on Model 1?

Only Genetic Algorithm did, on the seed-averaged winning-selector basis: AUC_all=
0.524 ± 0.042, AUC_AFTER_FS=0.638 ± 0.127,
AUC_gt=0.907 ± 0.003 (comfortably above the 0.90 floor). Its per-seed
worst-case selector still exceeded 0.70 on 1
of 3 seeds (max 0.776),
the same in-loop-proxy-vs-full-evaluation gap documented in Report 4.1 -- the fast ANOVA-only
in-loop signal drives the search but does not guarantee every selector is defeated on every
seed. Simulated Annealing (AUC_all=0.472 ± 0.041) shrank the pool to
N~34 (vs. GA's N~30) but its
AUC_AFTER_FS=0.745 ± 0.130 stayed above threshold -- consistent
with Report 4.1's finding that SA's single-chain, few-bit-flip local search gets stuck in a
shallower local optimum than GA's population-based search once the cost landscape gains the
second, harder-to-satisfy `auc_after_fs` objective. Random Peeling, with no cost-aware search,
again performed worst (AUC_AFTER_FS=0.796 ± 0.112).

### 4.2 Why did Model 3 reach full hardness with *both* SA and GA, unlike Model 1 or Madelon?

Model 3's plain linear-Gaussian structure (iid `X ~ N(0,1)`, `y = 1{X@beta* + noise >= median}`)
has no spiked/latent-factor covariance structure and no class-cluster hypercube geometry --
every active feature contributes additively and independently to the decision boundary, with
no higher-order interaction or redundancy to exploit. That makes the *marginal* signal of any
single active column, or any small subset thereof, closer to the *joint* signal than in either
Model 1 (where the latent factors `V` create correlated structure across the 5 active columns
that a classifier can partially recover from few samples) or Madelon (where `class_sep`
controls how much of the signal a small feature subset can capture, per Report 4.1). With
fewer higher-order shortcuts available, shrinking the *sample* count alone is comparatively
more effective at degrading both `auc_all` and the FS-recoverable `auc_after_fs` in lockstep --
both SA (N~28) and GA (N~25)
converged to small, fully-feasible subsets, and unlike Model 1, GA's worst-case selector never
exceeded threshold on any seed (0 of
3), nor did SA's (0
of 3) -- a cleaner, more robust result than either
Model 1 or the Madelon track achieved.

### 4.3 Cross-track comparison (Model 1 vs. Model 3 vs. Madelon/Report 4.1)

| Track | Methods reaching full Hard | GA worst-case-selector exceedance |
| --- | --- | --- |
| Madelon (Report 4.1) | 1 of 3 (GA only) | 1 of 3 seeds |
| Model 1 -- Spiked Covariance | 1 of 3 (GA only) | 1 of 3 seeds |
| Model 3 -- Sparse Linear | 2 of 3 (SA and GA) | 0 of 3 seeds |

Across all three tracks, Genetic Algorithm is consistently the only method (or one of the
methods) that reaches full seed-averaged hardness -- population-based search reliably
outperforms SA's single-chain local search once the cost landscape has two AUC objectives to
suppress simultaneously. Random Peeling never reaches feasibility on any track: with no
cost-aware search, it cannot react to the `auc_after_fs` signal at all. Model 3's structural
simplicity (no latent-factor/hypercube geometry) makes it the easiest track for row-subsetting
hardening to fully defeat.

## 5. Next Steps

- **Re-run at the literal spec budget (1000 SA iterations, GA population=50 x 40
  generations)** now that the reduced-budget run confirms the dual-constraint protocol works
  on both tracks -- the full budget may let Simulated Annealing also reach feasibility on
  Model 1, and would tighten Model 1's GA worst-case-selector gap.
- **Score the in-loop hardness signal against more than ANOVA alone** (as flagged in Report
  4.1) -- Model 1's GA still exceeds 0.70 for a non-ANOVA selector on
  1 of 3 seeds.
- **Investigate why Model 1's spiked/latent-factor structure resists hardening more than
  Model 3's plain linear structure** -- e.g. sweep `n_spikes` vs. `n_active_features` to see
  whether reducing spike multiplicity (more spikes than active features currently share the
  same 5-dimensional support) changes the gap.
- **Speed up the per-candidate evaluation cost** (currently ~5-7s per SA/GA candidate at
  P=5000, dominated by the `ExtraTrees(n_estimators=100, max_depth=3)` fit on `auc_all`) --
  e.g. fewer estimators, or a cheaper full-feature hardness proxy -- so the literal iteration
  budget becomes tractable within a single session rather than requiring hours of background
  execution.
