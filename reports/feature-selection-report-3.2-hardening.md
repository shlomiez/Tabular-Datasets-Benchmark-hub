# Report 3.2: Dataset Hardening Benchmark (Refactored, Two Tracks, Multi-Seed)

Source: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/hardening_benchmark_3_2_final/2026-08-23_10-27-54`

## Scope

Refactor of Report 3's hardening benchmark down to the two Experiment 3.2 tracks (Model 1: spiked covariance, Model 2: redundancy-free Madelon), each run across 3 seeds ([42, 43, 44]) and reported as mean +/- std. Each track runs Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm sample-selection hardening. Feature selection is evaluated **only** under the exact-budget Scenario B (`k=|GT|`) -- the k=50 budget-constrained scenario from Report 3 is dropped, since forcing a fixed k=50 budget regardless of the true support size reintroduces the noise-overfitting and precision-ceiling artifacts Report 3.1 identified. The FS-recovery AUC column is named `AUC_AFTER_FS` (renamed from `AUC_FS`) throughout, alongside `Precision_FS`, `Recall_FS`, and `F1_FS`.

## Model 1: Non-Redundant Spiked Covariance

Re-run of Experiment 2 (the original SNR-sweep hardening experiment), refactored to the non-redundant design: sparse spiked-covariance model, N=200 (100 pool / 100 test), P=5000 observed features, 5 latent spikes == |GT|=5 active features (one spike per active feature, so there is no redundancy/correlation block the way the original 3-spikes/50-active-feature design had), swept over 6 SNR values (0.01, 0.1, 0.5, 1, 2, 5). At every SNR point the full Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm hardening protocol is re-run across all seeds. The 5 active column indices are drawn uniformly at random out of P for every seed (not fixed at indices 0..4), so no FS algorithm can exploit positional bias. Hardening searches for a >= 50-sample training subset that pushes AUC_all down towards the <= 0.7 target while keeping the GT-only oracle AUC >= 0.9.

Ground-truth support size `|GT| = 5` -> exact-budget FS uses `k = 5`.

### SNR sweep, Scenario B (k=|GT|) exact-budget FS (mean ± std)

| SNR | Method | N (subset size) | AUC_all | AUC_gt_all | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.010 | Baseline | 100.0 ± 0.0 | 0.569 ± 0.009 | 0.945 ± 0.010 | 0.934 ± 0.040 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| 0.010 | Random Peeling | 90.0 ± 0.0 | 0.571 ± 0.082 | 0.941 ± 0.004 | 0.912 ± 0.060 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| 0.010 | Simulated Annealing | 50.0 ± 0.0 | 0.523 ± 0.108 | 0.952 ± 0.013 | 0.879 ± 0.040 | 0.600 ± 0.000 | 0.600 ± 0.000 | 0.600 ± 0.000 |
| 0.010 | Genetic Algorithm | 50.0 ± 0.0 | 0.509 ± 0.082 | 0.920 ± 0.015 | 0.770 ± 0.045 | 0.467 ± 0.115 | 0.467 ± 0.115 | 0.467 ± 0.115 |
| 0.100 | Baseline | 100.0 ± 0.0 | 0.566 ± 0.022 | 0.972 ± 0.005 | 0.954 ± 0.006 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| 0.100 | Random Peeling | 74.7 ± 4.6 | 0.614 ± 0.073 | 0.963 ± 0.019 | 0.950 ± 0.018 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| 0.100 | Simulated Annealing | 50.0 ± 0.0 | 0.518 ± 0.090 | 0.962 ± 0.010 | 0.937 ± 0.009 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| 0.100 | Genetic Algorithm | 50.0 ± 0.0 | 0.553 ± 0.110 | 0.940 ± 0.018 | 0.877 ± 0.039 | 0.733 ± 0.115 | 0.733 ± 0.115 | 0.733 ± 0.115 |
| 0.500 | Baseline | 100.0 ± 0.0 | 0.576 ± 0.022 | 0.973 ± 0.009 | 0.973 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 0.500 | Random Peeling | 83.3 ± 5.8 | 0.599 ± 0.048 | 0.969 ± 0.014 | 0.969 ± 0.014 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 0.500 | Simulated Annealing | 50.0 ± 0.0 | 0.516 ± 0.080 | 0.961 ± 0.008 | 0.961 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 0.500 | Genetic Algorithm | 50.0 ± 0.0 | 0.547 ± 0.114 | 0.938 ± 0.007 | 0.944 ± 0.004 | 0.933 ± 0.115 | 0.933 ± 0.115 | 0.933 ± 0.115 |
| 1.000 | Baseline | 100.0 ± 0.0 | 0.577 ± 0.021 | 0.973 ± 0.008 | 0.973 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 1.000 | Random Peeling | 78.0 ± 10.4 | 0.597 ± 0.060 | 0.962 ± 0.011 | 0.962 ± 0.011 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 1.000 | Simulated Annealing | 50.0 ± 0.0 | 0.517 ± 0.076 | 0.965 ± 0.007 | 0.965 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 1.000 | Genetic Algorithm | 50.0 ± 0.0 | 0.552 ± 0.115 | 0.934 ± 0.009 | 0.944 ± 0.008 | 0.933 ± 0.115 | 0.933 ± 0.115 | 0.933 ± 0.115 |
| 2.000 | Baseline | 100.0 ± 0.0 | 0.578 ± 0.021 | 0.971 ± 0.010 | 0.971 ± 0.010 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 2.000 | Random Peeling | 78.0 ± 10.4 | 0.597 ± 0.060 | 0.965 ± 0.013 | 0.965 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 2.000 | Simulated Annealing | 50.0 ± 0.0 | 0.521 ± 0.077 | 0.959 ± 0.011 | 0.959 ± 0.011 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 2.000 | Genetic Algorithm | 50.0 ± 0.0 | 0.552 ± 0.115 | 0.933 ± 0.005 | 0.941 ± 0.008 | 0.933 ± 0.115 | 0.933 ± 0.115 | 0.933 ± 0.115 |
| 5.000 | Baseline | 100.0 ± 0.0 | 0.579 ± 0.021 | 0.973 ± 0.009 | 0.973 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 5.000 | Random Peeling | 78.0 ± 10.4 | 0.596 ± 0.059 | 0.964 ± 0.015 | 0.964 ± 0.015 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 5.000 | Simulated Annealing | 50.0 ± 0.0 | 0.521 ± 0.078 | 0.956 ± 0.010 | 0.956 ± 0.010 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 5.000 | Genetic Algorithm | 50.0 ± 0.0 | 0.552 ± 0.113 | 0.938 ± 0.008 | 0.947 ± 0.008 | 0.933 ± 0.115 | 0.933 ± 0.115 | 0.933 ± 0.115 |

## Model 2: Redundancy-Free Madelon (Optuna-Tuned Easy Baseline)

Redundancy-free Madelon-like data (sklearn make_classification, n_redundant=0, n_repeated=0, so the active set equals the informative set exactly): the easy baseline configuration was located via a 60-trial Optuna search over n_samples/n_features/n_informative only -- class_sep is held fixed at make_classification's own default (1), not searched -- scored on the MEAN ExtraTrees AUC_all across the 3 evaluation seeds (42, 43, 44) with each seed re-drawing its own dataset, so the winning configuration is consistently easy rather than easy for one lucky seed. Winning configuration: N=2500 (1250 pool / 1250 test), P=300 features, n_informative=|GT|=2, class_sep=1 (fixed). Feature columns are randomly permuted after generation (generate_madelon_like_dataset's shuffle_features=True), so the 2 informative columns land at random positions rather than the first 2. Hardening then searches for a >= 50-sample training subset that pushes AUC_all down towards <= 0.7 while keeping the GT-oracle AUC >= 0.9 (auc_gt_all == auc_gt_info here since redundant/repeated=0).

Ground-truth support size `|GT| = 2` -> exact-budget FS uses `k = 2`.

### Sample-selection outcome and GT recovery

| Method | N (subset size) | AUC_all | AUC_gt_all | AUC_gt_info |
| --- | --- | --- | --- | --- |
| Baseline | 1250.0 ± 0.0 | 0.903 ± 0.032 | 0.952 ± 0.030 | 0.952 ± 0.030 |
| Random Peeling | 46.0 ± 0.0 | 0.691 ± 0.048 | 0.939 ± 0.041 | 0.939 ± 0.041 |
| Simulated Annealing | 927.0 ± 83.0 | 0.774 ± 0.071 | 0.952 ± 0.029 | 0.952 ± 0.029 |
| Genetic Algorithm | 514.3 ± 24.0 | 0.724 ± 0.053 | 0.950 ± 0.031 | 0.950 ± 0.031 |

### Scenario B: k=|GT| exact-budget FS (mean ± std)

| Method | k | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS |
| --- | --- | --- | --- | --- | --- |
| Baseline | 2 | 0.952 ± 0.030 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Random Peeling | 2 | 0.924 ± 0.045 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| Simulated Annealing | 2 | 0.952 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Genetic Algorithm | 2 | 0.950 ± 0.031 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
