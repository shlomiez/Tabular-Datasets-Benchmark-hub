# Report 3.2.2: Dataset Hardening Benchmark (Madelon, Non-Linear Hypercube Focus)

Source: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/hardening_benchmark_3_2_2/2026-08-25_00-42-55`

## Scope

Refinement of Report 3.2's Model 2 (redundancy-free Madelon) track: the ground-truth support is locked at exactly |GT|=5 active features (n_informative=5, n_redundant=0, n_repeated=0), and n_clusters_per_class=2 with make_classification's hypercube=True default is deliberately preserved, so the 5 active features encode class membership only jointly (via hypercube-vertex cluster membership) -- enforcing genuine multi-feature, non-linear synergy rather than single-feature marginal separability. Run across 3 seeds ([42, 43, 44]) and reported as mean +/- std. Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm sample-selection hardening is run on the locked configuration; feature selection is evaluated only under the exact-budget Scenario B (`k=|GT|=5`). The FS-recovery AUC column is named `AUC_AFTER_FS` (renamed from `AUC_FS`).

## Model 2: Non-Linear (Hypercube) Redundancy-Free Madelon

Non-linear, redundancy-free Madelon-like data (sklearn make_classification, n_redundant=0, n_repeated=0, n_informative=|GT|=5 fixed): unlike the Report 3.2 search (which let n_informative float down to a minimal-GT winner), the ground-truth support is locked at exactly 5 active features, and n_clusters_per_class=2 together with make_classification's hypercube=True default is preserved deliberately, so the 5 active features must jointly encode class membership through which hypercube-vertex cluster a sample falls near -- a non-linear, multi-feature-synergy structure (no single active feature is marginally informative on its own) rather than a linearly separable one. Optuna searched only n_samples ∈ [200, 400] (step 25), n_features ∈ [2500, 5000] (step 500), and class_sep ∈ [0.5, 2], scoring each trial on the MEAN ExtraTrees AUC_all across 3 evaluation seeds ([42, 43, 44]) with each seed re-drawing its own dataset. The objective maximized AUC_all with a soft target of >= 0.75 while requiring the GT-only oracle AUC_gt to stay >= 0.9 (as close to 1.0 as the search could manage). Winning configuration: N=375 (188 pool / 187 test), P=3500 features, n_informative=|GT|=5, class_sep=1.998, achieving AUC_all=0.786 ± 0.075 and AUC_gt=0.998 ± 0.002 across the evaluation seeds. Feature columns are randomly permuted after generation (generate_madelon_like_dataset's shuffle_features=True), so the 5 active columns land at random positions. Hardening then searches for a >= 50-sample training subset that pushes AUC_all down towards <= 0.7 while keeping the GT-oracle AUC >= 0.9 (auc_gt_all == auc_gt_info here since redundant/repeated=0).

Ground-truth support size `|GT| = 5` -> exact-budget FS uses `k = 5`.

### Sample-selection outcome and GT recovery

| Method | N (subset size) | AUC_all | AUC_gt |
| --- | --- | --- | --- |
| Baseline | 187.0 ± 0.0 | 0.786 ± 0.092 | 0.998 ± 0.002 |
| Random Peeling | 46.0 ± 0.0 | 0.591 ± 0.002 | 0.999 ± 0.000 |
| Simulated Annealing | 50.0 ± 0.0 | 0.591 ± 0.052 | 0.997 ± 0.002 |
| Genetic Algorithm | 50.0 ± 0.0 | 0.626 ± 0.033 | 0.999 ± 0.001 |

### Scenario B: k=|GT| exact-budget FS (mean ± std)

| Method | k | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS |
| --- | --- | --- | --- | --- | --- |
| Baseline | 5 | 0.999 ± 0.001 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| Random Peeling | 5 | 0.957 ± 0.065 | 0.533 ± 0.115 | 0.533 ± 0.115 | 0.533 ± 0.115 |
| Simulated Annealing | 5 | 0.880 ± 0.198 | 0.400 ± 0.200 | 0.400 ± 0.200 | 0.400 ± 0.200 |
| Genetic Algorithm | 5 | 0.974 ± 0.029 | 0.467 ± 0.231 | 0.467 ± 0.231 | 0.467 ± 0.231 |
