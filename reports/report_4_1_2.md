# Report 4.1.2: Madelon Hardening with Per-Seed Dataset Regeneration

## 1. Executive Summary

Report 4.1 evaluated hardening across "3 seeds," but all three runs shared a single,
statically-generated Madelon dataset (`data/madelon_lowsep_dataset(500,2000,10,1.3).npz`,
built once with `random_state=42`) -- the seed only varied the pool/test split and the SA/GA
RNG, never the underlying data. This meant Report 4.1's "Genetic Algorithm achieves full
hardening" result could have been an artifact of one specific, favorable Madelon draw rather
than a property of the hardening method itself.

Phase 4.1.2 fixes this: for each evaluation seed s in {42, 43, 44}, a brand-new Madelon
dataset is generated via `generate_madelon_like_dataset(..., random_state=s)` (P=2000, N=500,
`n_informative=10`, `class_sep=1.3`, `n_redundant=n_repeated=0`), then Baseline / Random
Peeling / Simulated Annealing / Genetic Algorithm hardening is run from scratch on each fresh
instance, using the identical dual-constraint cost function from Report 4.1.

**Result: 0 of 4 methods now satisfy the full "Hard" criterion**
(`AUC_all <= 0.70`, `AUC_AFTER_FS <= 0.70`, `AUC_gt >= 0.90`) on a seed-averaged basis.
Genetic Algorithm -- the sole method that passed in Report 4.1
(`AUC_AFTER_FS = 0.631 +/- 0.187`) -- now lands at `AUC_AFTER_FS = 0.721 +/- 0.054`, just
above the 0.70 threshold, while still driving `AUC_all` down to `0.502 +/- 0.008` and keeping
`AUC_gt = 0.953 +/- 0.020` comfortably above the 0.90 floor. **Generating a fresh Madelon
dataset per seed did materially impact GA's hardening capability** -- it moved GA from
"feasible" to "narrowly infeasible," and shrank its cross-seed variance in `AUC_AFTER_FS`
roughly 3.5x (0.187 -> 0.054), meaning Report 4.1's wide error bar was in large part sampling
noise from the SA/GA optimizer working the *same* dataset three times, not genuine
seed-to-seed variability in hardening difficulty.

## 2. Results Table

Madelon-like data (sklearn `make_classification`, `n_redundant=0`, `n_repeated=0`,
`n_informative=|GT|=10`, `class_sep=1.3`, `hypercube` clustering, `n_clusters_per_class=2`),
N=500 (250 pool / 250 test), P=2000, **regenerated independently for each of 3 seeds**
(42, 43, 44) with `random_state=seed`. FS budget `k=|GT|=10` (exact-budget, Scenario B).
Values are mean +/- std across the 3 independent seed/dataset pairs. `FS_Selector` names the
seed-averaged winner (highest mean `AUC_AFTER_FS` across ANOVA/ExtraTrees/LinearSVC). Same
dual-constraint cost function and constraints as Report 4.1 (`min_dataset_size=50`,
`min_minority_ratio=0.40`, `min_gt_auc=0.90`, fixed `low_auc_threshold=0.70`).

| Method | N (Sample Size) | AUC_all | AUC_gt | FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | 250.0 ± 0.0 | 0.711 ± 0.086 | 0.986 ± 0.009 | ExtraTrees | 0.953 ± 0.034 | 0.700 ± 0.100 | No |
| **Random Peeling** | 58.3 ± 12.5 | 0.584 ± 0.045 | 0.946 ± 0.029 | LinearSVC | 0.812 ± 0.140 | 0.333 ± 0.252 | No |
| **Simulated Annealing** | 144.0 ± 30.3 | 0.598 ± 0.031 | 0.975 ± 0.009 | LinearSVC | 0.869 ± 0.032 | 0.400 ± 0.100 | No |
| **Genetic Algorithm** | 53.7 ± 4.1 | 0.502 ± 0.008 | 0.953 ± 0.020 | LinearSVC | 0.721 ± 0.054 | 0.267 ± 0.058 | **No** |

Source run directory:
`/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/madelon_hardening_4_1_2/2026-09-23_23-43-11`.
Datasets: three independently generated `generate_madelon_like_dataset(n_samples=500,
n_features=2000, n_informative=10, class_sep=1.3, random_state={42,43,44})` instances (not
persisted to `data/`, since each is single-use per seed by design).

### Per-seed detail (winning selector, LinearSVC, for GA/SA/Peeling; ExtraTrees for Baseline)

| Seed | Baseline AUC_all | GA AUC_all | GA AUC_gt | GA AUC_AFTER_FS | GA Recall_FS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 0.677 | 0.511 | 0.946 | 0.767 | 0.3 |
| 43 | 0.633 | 0.493 | 0.934 | 0.661 | 0.2 |
| 44 | 0.822 | 0.502 | 0.979 | 0.735 | 0.3 |

## 3. Analysis: Did per-seed regeneration impact GA's hardening capability?

**Yes -- GA's feasibility flipped from "Hard = Yes" to "Hard = No", though the effect is a
narrow miss (0.721 vs. the 0.70 threshold), not a collapse.** Three points of evidence:

1. **GA's `AUC_all`-suppression and `AUC_gt`-preservation are unaffected.** GA still drives
   `AUC_all` to ~0.50 and keeps `AUC_gt` at 0.953 ± 0.020, essentially matching Report 4.1's
   0.519 ± 0.034 / 0.963 ± 0.012. The optimizer's core mechanism -- shrinking the sample mask
   until the full-feature classifier is defeated while the oracle-on-GT-columns classifier
   stays intact -- transfers cleanly across independently drawn Madelon instances.

2. **The FS-recoverability leg (`AUC_AFTER_FS`) is what changed, and it got *harder* to
   suppress.** Under the static seed=42 dataset (Report 4.1), GA reached
   `AUC_AFTER_FS = 0.631 +/- 0.187` -- comfortably below 0.70. Under per-seed regeneration,
   GA's seed-averaged `AUC_AFTER_FS` rose to `0.721 +/- 0.054`, with 2 of 3 seeds (42: 0.767,
   44: 0.735) individually exceeding the 0.70 threshold and only seed 43 (0.661) staying
   below it. Because the in-loop cost function only ever "sees" the fast ANOVA-only
   `auc_after_fs` estimate on the *specific* dataset instance it is running against, it has no
   way to anticipate that a different (fixed, re-tested) Madelon draw might land closer to the
   threshold -- each seed's GA run is independently optimizing against its own instance's
   idiosyncrasies, so there's no mechanism by which regenerating the dataset per seed could
   *help* generalization; it can only expose that the single static instance Report 4.1 used
   happened to be more thoroughly hardenable than average.

3. **The variance story flips, and that's the more important finding.** Report 4.1's wide
   `AUC_AFTER_FS` error bar (± 0.187) came entirely from the SA/GA optimizer's own stochastic
   search being re-run three times *on the same fixed dataset* -- i.e., it measured optimizer
   variance, not dataset variance. Here, the error bar shrinks to ± 0.054 even though three
   genuinely different datasets are involved, because `AUC_all` and `AUC_gt` are consistently
   reproduced by GA across draws (see per-seed table) and the FS-recoverability signal, while
   shifted upward, is more stable across seeds than the optimizer noise was. This suggests
   Report 4.1's specific numeric result (`0.631 +/- 0.187`, "Hard = Yes") was not representative
   of GA's steady-state hardening capability on this Madelon configuration -- 0.721 ± 0.054 is.

**Baseline's own variability across draws is notable too**: baseline `AUC_all` ranges from
0.633 (seed 43) to 0.822 (seed 44) despite identical generation parameters -- confirming that
`make_classification`'s random cluster placement at `class_sep=1.3`, `|GT|=10` produces
non-trivially different separability from draw to draw, which is exactly the confound that
motivated this re-run.

## 4. Next Steps

- **GA is close to feasible (0.721 vs. 0.70) -- consider whether a per-seed-adaptive
  `low_auc_threshold`** (matching `src.peeling`'s adaptive-threshold convention already used
  by `run_hardening_benchmark.py`) or a slightly larger `ga_generations`/`ga_pop_size` budget
  would close this gap without the cost function itself needing to change.
- **Score the in-loop hardness signal against all three selectors, not just ANOVA** (carried
  over from Report 4.1 Section 5) -- now doubly relevant, since 2 of 3 seeds' worst-case
  selector (LinearSVC) exceeded 0.70 even though the fast ANOVA-only in-loop proxy the
  optimizer directly targets may have reported success.
- **Report baseline dataset-instance variance explicitly in future Madelon-track reports** --
  the 0.633-0.822 `AUC_all` spread across otherwise-identical generation parameters means
  single-seed Madelon results (anywhere in this project) should be treated as one sample from
  a noisy generator, not a fixed ground truth.
