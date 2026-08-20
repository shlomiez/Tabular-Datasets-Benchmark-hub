# SNR Impact and Madelon Hardening Summary

## Experimental setup

- Vector 1 uses the spiked covariance model `X = V Rho + sigma Z` with `SNR = ||V Rho||_F^2 / ||sigma Z||_F^2`.
- Vector 2 uses a Madelon-like dataset with 5 informative, 20 redundant, 25 repeated, and 4950 noise features.
- Hardening methods: Baseline, Random Peeling, Simulated Annealing, and Genetic Algorithm.

## Vector 1: SNR impact

- Source run: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/snr_impact_experiment/2026-07-21_00-46-46`
- Lowest mean AUC_all: **Simulated Annealing** (0.677)
- Highest mean AUC_gt: **Baseline** (0.995)

| method | mean_auc_all | mean_auc_fs | mean_auc_gt | mean_dataset_size |
| --- | --- | --- | --- | --- |
| Simulated Annealing | 0.677 | 0.983 | 0.983 | 64.000 |
| Genetic Algorithm | 0.681 | 0.969 | 0.982 | 50.000 |
| Random Peeling | 0.874 | 0.989 | 0.991 | 46.000 |
| Baseline | 0.895 | 0.994 | 0.995 | 100.000 |

### AUC_all by SNR and method

| snr | Baseline | Genetic Algorithm | Random Peeling | Simulated Annealing |
| --- | --- | --- | --- | --- |
| 2.000 | 0.902 | 0.672 | 0.880 | 0.582 |
| 1.500 | 0.892 | 0.694 | 0.876 | 0.693 |
| 1.000 | 0.894 | 0.679 | 0.888 | 0.698 |
| 0.500 | 0.898 | 0.674 | 0.880 | 0.695 |
| 0.250 | 0.890 | 0.683 | 0.844 | 0.718 |

## Vector 2: Madelon-like hardening

- Source run: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/madelon_hardening_experiment/2026-07-21_01-30-05`
- Highest AUC_FS: **Baseline** (0.690)
- Largest redundancy gap: **Simulated Annealing** (0.100)

| method | dataset_size_n | auc_all | auc_fs | auc_gt_info | auc_gt_all | redundancy_gap |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 100 | 0.618 | 0.690 | 0.710 | 0.724 | 0.014 |
| Random Peeling | 90 | 0.628 | 0.671 | 0.732 | 0.742 | 0.010 |
| Simulated Annealing | 51 | 0.624 | 0.622 | 0.784 | 0.884 | 0.100 |
| Genetic Algorithm | 54 | 0.541 | 0.680 | 0.814 | 0.887 | 0.072 |

## Interpretation

- Lower AUC_all indicates a harder dataset under the full feature space.
- AUC_FS measures recoverable signal after ANOVA, ExtraTrees, or LinearSVC feature selection.
- `redundancy_gap = AUC_GT_all - AUC_GT_info` isolates the contribution of redundant and repeated active features.
