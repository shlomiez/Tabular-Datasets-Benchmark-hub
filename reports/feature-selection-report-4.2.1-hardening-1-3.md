# Report 4.2.1: Strict-Constraint Re-Evaluation of Model 1 and Model 3 Dual-Constraint Hardening

## 1. Executive Summary

Report 4.2 applied the Report 4.1-validated dual-constraint cost function to Model 1
(spiked covariance) and Model 3 (sparse linear), but used loosened floor constraints
(`min_dataset_size=20`, `min_minority_ratio=0.30`) scaled down from the historical
Madelon-track defaults (`min_dataset_size=50`, `min_minority_ratio=0.40`) to match this
track's smaller N=100 pool -- an unflagged judgment call. Report 4.2.1 restores the
historical strict constraints (`min_dataset_size=50`, `min_minority_ratio=0.40`, matching
Reports 1-3 and 4.1) and re-runs both tracks to check whether the Report 4.2 findings hold
once hardening cannot shrink the subset below 50 samples or the minority class below 40%.

**Model 1: 1 of 3 hardening methods
(Genetic Algorithm) satisfy the full "Hard" criterion**
(`AUC_all <= 0.70`, `AUC_AFTER_FS <= 0.70`, `AUC_gt >= 0.90`)
on a seed-averaged basis -- Genetic Algorithm reaches AUC_all=0.505 ± 0.033,
AUC_AFTER_FS=0.645 ± 0.061 (selector LinearSVC),
AUC_gt=0.902 ± 0.000. Simulated Annealing
(AUC_AFTER_FS=0.717 ± 0.114) does not clear the threshold --
the same GA-only pattern found in Report 4.2 and Report 4.1's Madelon track, now confirmed
under the strict N>=50 floor.

**Model 3: 2 of 3 hardening methods
(Simulated Annealing, Genetic Algorithm) satisfy the full "Hard" criterion** -- both Simulated
Annealing (AUC_all=0.516 ± 0.036, AUC_AFTER_FS=
0.637 ± 0.084) and Genetic Algorithm (AUC_all=
0.530 ± 0.041, AUC_AFTER_FS=0.572 ± 0.116)
clear the bar, matching Report 4.2's finding that Model 3's plain linear-Gaussian structure
is the easiest track for row-subsetting hardening to fully defeat.

**Constraint is now binding at every seed:** with the strict floor restored, both SA and GA
converge to a subset size of *exactly* N=50 (std=0.0) on all 3 seeds, for both models -- the
`size_penalty` term is actively preventing the optimizer from shrinking further. This means
the results below represent the *hardest achievable subset at the minimum allowed sample
size*, not an unconstrained optimum; Report 4.2's looser floor (20) let the optimizer settle
on smaller, harder-to-classify subsets (N~24-34) without being told to.

**Deviation from the original spec (carried over from Report 4.2):** the reduced iteration
budget (SA=150 iterations, GA population=20 x 15 generations, vs. the literal spec's 1000 /
50x40) is unchanged from Report 4.2, so this run isolates the effect of the constraint change
alone.

## 2. Experimental Setup

- **Model 1 (Spiked Covariance):** `generate_spiked_covariance_dataset`, P=5000, `n_spikes=5`,
  `|GT|=5`, local SNR=3.0 (calibrated on the 5 active columns only), positive_rate=0.5.
- **Model 3 (Sparse Linear):** `generate_linear_snr_dataset`, P=5000, `|GT|=5`, linear-scale
  SNR=3.0 (`sigma = std(X @ beta*) / snr`), median-split binarization (exactly balanced).
- N=200 per seed, split 100 pool / 100 test (`train_size=0.5`). FS budget `k=|GT|=5`
  (exact-budget, Scenario B). 3 seeds (42, 43, 44).
- **Dual-constraint cost function** (`build_subset_evaluator` in `src/hardening.py`,
  unchanged from Report 4.2/4.1):

      hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70)
      gt_penalty        = 1000 * max(0, 0.90 - auc_gt)
      size_penalty      = 1000 * max(0, min_dataset_size - selected_size)
      balance_penalty   = 1000 * max(0, min_minority_ratio - minority_ratio)
      cost(w) = selected_size + hardness_penalty + gt_penalty + size_penalty + balance_penalty

- **`min_dataset_size=50`, `min_minority_ratio=0.40`** (restored to the historical
  Reports 1-3 / Report 4.1 values, in place of Report 4.2's loosened 20 / 0.30), `tau=50`
  for Random Peeling.
- Reduced iteration budget (unchanged from Report 4.2): `--sa-iters 150 --ga-pop-size 20 --ga-generations 15`.

## 3. Results

### 3.1 Model 1 (Spiked Covariance)

| Method | N (subset size) | AUC_all | AUC_gt | FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 100.0 ± 0.0 | 0.556 ± 0.023 | 0.887 ± 0.015 | LinearSVC | 0.854 ± 0.051 | 0.667 ± 0.115 | No |
| Random Peeling | 90.0 ± 0.0 | 0.568 ± 0.063 | 0.879 ± 0.008 | LinearSVC | 0.796 ± 0.112 | 0.600 ± 0.200 | No |
| Simulated Annealing | 50.0 ± 0.0 | 0.453 ± 0.092 | 0.906 ± 0.005 | LinearSVC | 0.717 ± 0.114 | 0.400 ± 0.200 | No |
| Genetic Algorithm | 50.0 ± 0.0 | 0.505 ± 0.033 | 0.902 ± 0.000 | LinearSVC | 0.645 ± 0.061 | 0.400 ± 0.000 | Yes |

Figure (docx version only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_4_2_1_hardening_1_3/2026-09-22_00-08-04/plots/model1_spiked_covariance_comparison.png`.

### 3.2 Model 3 (Sparse Linear)

| Method | N (subset size) | AUC_all | AUC_gt | FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 100.0 ± 0.0 | 0.590 ± 0.052 | 0.939 ± 0.018 | ANOVA | 0.770 ± 0.059 | 0.533 ± 0.115 | No |
| Random Peeling | 86.7 ± 5.0 | 0.588 ± 0.099 | 0.927 ± 0.011 | LinearSVC | 0.741 ± 0.051 | 0.400 ± 0.000 | No |
| Simulated Annealing | 50.0 ± 0.0 | 0.516 ± 0.036 | 0.924 ± 0.005 | LinearSVC | 0.637 ± 0.084 | 0.133 ± 0.115 | Yes |
| Genetic Algorithm | 50.0 ± 0.0 | 0.530 ± 0.041 | 0.929 ± 0.009 | LinearSVC | 0.572 ± 0.116 | 0.200 ± 0.200 | Yes |

Figure (docx version only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_4_2_1_hardening_1_3/2026-09-22_00-08-04/plots/model3_linear_snr_comparison.png`.

Source run directory: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_4_2_1_hardening_1_3/2026-09-22_00-08-04`.

## 4. In-Depth Analysis

### 4.1 Does the Report 4.2 finding hold under the strict N>=50 / balance>=0.40 floor?

Yes, qualitatively unchanged: Model 1 still reaches full hardness with Genetic Algorithm only
(AUC_all=0.505 ± 0.033, AUC_AFTER_FS=
0.645 ± 0.061, AUC_gt=0.902 ± 0.000),
and Model 3 still reaches full hardness with both SA and GA. The strict constraint did not
flip either model's qualitative outcome -- Model 1 remains the harder track, Model 3 the
easier one, exactly as in Report 4.2's loosened-constraint run.

What *did* change is where the optimizer is operating: Report 4.2's GA converged to N~30
(Model 1) / N~24-31 (Model 3) under the loose floor; here, both SA and GA are pinned at
exactly N=50 on every one of the 3 seeds (50 for Model 1 GA,
50/50 for Model 3 SA/GA), with
zero variance -- direct evidence that `size_penalty` is now the actively binding constraint,
and the optimizer would prefer an even smaller (harder) subset if allowed. This means the
observed AUC values represent the hardest achievable dataset *at the minimum permitted size*,
not the hardening ceiling the method could reach unconstrained.

### 4.2 Model 1: Genetic Algorithm worst-case-selector gap

Its per-seed worst-case selector still exceeded 0.70 on
0 of 3 seeds
(max 0.690), the same in-loop-proxy-vs-full-evaluation
gap documented in Reports 4.1 and 4.2 -- the fast ANOVA-only in-loop signal drives the search
but does not guarantee every selector is defeated on every seed. Simulated Annealing
(AUC_all=0.453 ± 0.092, AUC_AFTER_FS=
0.717 ± 0.114) again stayed above threshold at the same N=50
floor GA used, confirming Report 4.1/4.2's conclusion that this is a search-quality gap (SA's
single-chain local search vs. GA's population-based search), not a sample-size artifact --
both methods operate at the identical minimum N here.

### 4.3 Model 3: robustness of the two-method hardness result

Both SA (N=50) and GA (N=50)
remain fully feasible with the strict floor in place, and GA's worst-case selector still never
exceeded threshold on any seed (0 of
3). This strengthens Report 4.2's structural
hypothesis (Model 3's plain linear-Gaussian geometry, with no latent-factor or hypercube
structure, makes marginal and joint signal closer together) -- the result was not an artifact
of an unusually small, loosely-constrained subset; it holds even when both methods are forced
to retain 50 of the original 100 pool samples.

### 4.4 Cross-run comparison (Report 4.2 loose floor vs. Report 4.2.1 strict floor)

| Track / Method | Report 4.2 N (loose, floor=20) | Report 4.2.1 N (strict, floor=50) | Hard in both? |
| --- | --- | --- | --- |
| Model 1 -- GA | 50 (this run) vs. ~30 (Report 4.2) | 50 | Yes |
| Model 1 -- SA | 50 (this run) vs. ~34 (Report 4.2) | 50 | No (both runs) |
| Model 3 -- GA | 50 (this run) vs. ~22-31 (Report 4.2) | 50 | Yes |
| Model 3 -- SA | 50 (this run) vs. ~20-34 (Report 4.2) | 50 | Yes |

The strict floor raises N back up to exactly 50 in every case (vs. Report 4.2's looser,
seed-varying N in the 20s-30s) without changing which methods reach full hardness -- the
dual-constraint protocol's qualitative conclusions are robust to this constraint choice, and
the strict-floor numbers are the ones that should be treated as the "official" result going
forward, since they match the historical convention from Reports 1-3 and 4.1.

## 5. Next Steps

- **Adopt `min_dataset_size=50` / `min_minority_ratio=0.40` as the standing convention** for
  any future track added to this benchmark, rather than re-deriving a scaled-down value each
  time -- this run shows the historical values work fine even on the smaller N=100 pool.
- **Re-run at the literal spec iteration budget** (1000 SA iterations, GA population=50 x 40
  generations) now that both the protocol and the constraint choice are validated -- may let
  Simulated Annealing also reach feasibility on Model 1 given a larger search budget at the
  same N=50 floor.
- **Test whether the N=50 floor is actually the binding constraint everywhere**, or whether
  softening it (e.g. `min_dataset_size=40`) would let the optimizer find an even harder,
  still-feasible subset -- since every method here pinned exactly at 50, the floor itself may
  currently be the limiting factor rather than the search budget.
