# Report 5: Dataset Hardening Benchmark

Phase 5.0.0: size-matched random controls, STG-style signed coefficients, per-seed dataset regeneration, and the full search budget on all three models.

## 1. Executive Summary and Supervisor Feedback Integration

### 1.1 What changed from Report 4

- **Size-matched random control (Dan).** For each SA or GA sample mask with N_opt samples, we draw 20 random masks with exactly N_opt samples. Each random mask also keeps the same number of samples per class as the optimizer mask. We score each mask with the same full evaluation.
- **STG-style signed coefficients for Model 3 (Ofir).** Each active coefficient $\beta^*_j$ is drawn uniformly from $\{-1, +1\}$ (Yamada et al., 2020). Report 4 used $\beta^*_j = +1$ for all active features.
- **Per-seed dataset regeneration.** For each seed s in {42, 43, 44}, each model generates a new dataset with random_state = s. Report 4 regenerated only the Madelon dataset per seed.
- **Independent holdout split.** SA and GA score each candidate mask on the test split. Thus a low test AUC can also come from a mask that fits that test split. We add a third split (holdout) that the search never sees, and we score every method on it.
- **Full search budget on all models.** SA = 1000 iterations, GA = 50 x 40 (population x generations). Report 4 used SA = 150 and GA = 20 x 15 for Models 1 and 3.
- **Larger pool for Models 1 and 3.** The pool is now 200 samples (Report 4: 100). This gives the optimizer room below the full pool before it reaches the N >= 50 floor.
- **Unchanged.** The cost function, the constraints (min_dataset_size = 50, min_minority_ratio = 0.40, $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$, hardness threshold 0.70), the FS selectors, and the seed-averaged winner rule are the same as in Report 4.

### 1.2 Key results

- **Model 1 (Spiked Covariance).** Methods that satisfy the full Hard criterion: Genetic Algorithm (GA). GA keeps N = 50 samples. Strongest-selector AUC_AFTER_FS: GA 0.698 vs. its control 0.748 on test (Fisher p = 0.237), and 0.727 vs. 0.750 on holdout (Fisher p = 0.237). On holdout, sample selection causes 18% of the drop from Baseline, and sample size causes the remainder. Verdict for GA: sample-size degradation (no significant difference from the size-matched control).
- **Model 2 (Madelon).** Methods that satisfy the full Hard criterion: Genetic Algorithm (GA). GA keeps N = 55 samples. Strongest-selector AUC_AFTER_FS: GA 0.676 vs. its control 0.782 on test (Fisher p = 0.036), and 0.702 vs. 0.800 on holdout (Fisher p = 0.036). On holdout, sample selection causes 41% of the drop from Baseline, and sample size causes the remainder. Verdict for GA: true adversarial selection (significant on the unseen holdout split).
- **Model 3 (Sparse Linear, signed beta).** Methods that satisfy the full Hard criterion: Simulated Annealing (SA), Genetic Algorithm (GA); size-matched controls that also satisfy it: SA Control (Random N_SA). GA keeps N = 50 samples. Strongest-selector AUC_AFTER_FS: GA 0.555 vs. its control 0.593 on test (Fisher p = 0.211), and 0.545 vs. 0.592 on holdout (Fisher p = 0.326). On holdout, sample selection causes 12% of the drop from Baseline, and sample size causes the remainder. Verdict for GA: sample-size degradation (no significant difference from the size-matched control).

**Answer to the control-group question.** The GA collapse in AUC_AFTER_FS is true adversarial selection for Model 2: GA is significantly harder than random subsets of the same size and class balance, also on data that the search never saw. For Model 1, Model 3, the collapse is mainly a sample-size effect: random subsets of the same size are almost as hard as the GA subset. In these models, the optimizer still keeps more GT signal (higher AUC_gt) than the random controls (Section 4.5). Section 4 gives the full statistical analysis.

**Transfer to the holdout split.** No hardening method satisfies the full Hard criterion on the holdout split. The GA mask on holdout: Model 1: $\mathrm{AUC}_{\mathrm{AFTER\_FS}} = 0.727 > 0.70$, $\mathrm{AUC}_{\mathrm{gt}} = 0.884 < 0.90$; Model 2: $\mathrm{AUC}_{\mathrm{AFTER\_FS}} = 0.702 > 0.70$; Model 3: $\mathrm{AUC}_{\mathrm{gt}} = 0.879 < 0.90$. The search enforces all constraints on the test split only, including the $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$ floor. Thus the margins on the test split are partly fitted to that split, and the dataset is only marginally Hard on new data.

**Calibration note.** At full N, the Baseline of Model 1 (AUC_gt = 0.889 ± 0.027) is below the 0.90 target. Thus local SNR = 3.0 does not fully satisfy the $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$ condition for this model. Report 4 showed the same result (0.887). The hardened subsets satisfy the condition, because the gt_penalty term in the cost function enforces it.

**Sign interference (Model 3).** The signed coefficients do not decrease FS recovery at full N. Baseline LinearSVC recall is 1.00 (signed) vs. 1.00 (unsigned), and ANOVA recall is 0.93 vs. 0.93. Section 4.6 explains why: the features of Model 3 are independent, so the sign of $\beta^*_j$ does not change the marginal signal of feature $j$.

## 2. Experimental Setup and Technical Specifications

### 2.1 Data models

**Table 1. Data models and splits. N (Sample Size) in the result tables is the number of pool samples a method keeps.**

| Model | Generator | P | \|GT\| | Signal | Pool / test / holdout | FS budget k |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | `generate_spiked_covariance_dataset` | 5000 | 5 | $n_{\mathrm{spikes}} = 5$, local $\mathrm{SNR} = 3.0$ on the GT columns, positive_rate = 0.5 | 200 / 200 / 200 | 5 |
| Model 2 (Madelon) | `generate_madelon_like_dataset` | 2000 | 10 | class_sep = 1.3, hypercube, 2 clusters per class, no redundant or repeated features, flip_y = 0.01 | 250 / 250 / 250 | 10 |
| Model 3 (Sparse Linear) | `generate_linear_snr_dataset(signed_beta=True)` | 5000 | 5 | $X_{ij} \sim N(0, 1)$ iid, $\beta^*_j \sim U\{-1, +1\}$, $\mathrm{SNR} = \mathrm{std}(X\beta^*) / \sigma = 3.0$, median split | 200 / 200 / 200 | 5 |

Model 2 keeps the Report 4 Madelon configuration (N = 500, 250 pool / 250 test), regenerated per seed. We draw the 250 holdout samples from the same generator call. For each seed, the generator makes all splits from one dataset. A stratified split then separates holdout, test and pool.

### 2.2 Cost function (unchanged from Report 4)

SA and GA minimize the dual-constraint cost of `build_subset_evaluator` in `src/hardening.py`. For a sample mask $w \in \{0, 1\}^{N_{\mathrm{pool}}}$:

$$\text{selected\_N} = \sum_{i} w_i$$

$$\text{minority\_ratio} = \frac{\min(N_1, N_0)}{\text{selected\_N}}$$

$$\text{size\_penalty} = 1000 \cdot \max\left(0,\; 50 - \text{selected\_N}\right)$$

$$\text{balance\_penalty} = 1000 \cdot \max\left(0,\; 0.40 - \text{minority\_ratio}\right)$$

$$\text{gt\_penalty} = 1000 \cdot \max\left(0,\; 0.90 - \mathrm{AUC}_{\mathrm{gt}}\right)$$

$$\text{hardness\_penalty} = 1000 \cdot \max\left(0,\; \max(\mathrm{AUC}_{\mathrm{all}}, \mathrm{AUC}_{\mathrm{AFTER\_FS}}) - 0.70\right)$$

$$\mathrm{Cost}(w) = \text{selected\_N} + \text{hardness\_penalty} + \text{gt\_penalty} + \text{size\_penalty} + \text{balance\_penalty}$$

Inside the search loop, a fast ANOVA selector (k = |GT|) estimates AUC_AFTER_FS. The selected_N term makes the optimizer prefer the smallest feasible mask. Thus SA and GA usually stop at the N = 50 floor when they find a feasible mask.

### 2.3 Evaluation protocol

- **Classifier.** ExtraTrees (100 trees, class_weight = balanced). Depth 3 on the full P features; deeper trees on narrow GT or FS subsets.
- **AUC_all.** All P features. **AUC_gt.** Oracle classifier on the true GT features. **AUC_AFTER_FS.** Classifier on the k features from each FS selector (ANOVA, ExtraTrees, LinearSVC-L1), k = |GT|.
- **Best FS_Selector (tables in Section 3).** The selector with the highest seed-averaged AUC_AFTER_FS (Report 4 rule).
- **Hard (seed-avg).** $\mathrm{AUC}_{\mathrm{all}} \le 0.70$, $\mathrm{AUC}_{\mathrm{AFTER\_FS}} \le 0.70$, and $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$, on seed means.
- **Control rows.** Each control row averages the 20 random masks per seed first, then takes the mean and std over the 3 seeds, as for the other methods.
- **Random Peeling.** `peeling_procedure` with $\tau = 50$ and the fixed threshold 0.70.
- **Search budget.** SA = 1000 iterations, GA = 50 x 40 (population x generations). SA uses seed s; GA uses seed s + 1; the control masks use seed s + 1000.

### 2.4 Size-matched control and statistical test

For each seed and each optimizer, we draw 20 control masks. Each control mask selects, at random and without replacement, the same number of class-0 samples and class-1 samples as the optimizer mask. Thus the control matches N_opt and the class balance. The only difference is how the samples are chosen.

The test statistic is the AUC_AFTER_FS of the strongest selector per seed (the maximum over the three selectors). This is the conservative choice, because an attacker uses the best selector. For each seed, with $R = 20$ control masks, the one-sided empirical p-value is:

$$p = \frac{1 + \#\{r : \mathrm{AUC}^{\mathrm{ctrl}}_r \le \mathrm{AUC}^{\mathrm{opt}}\}}{R + 1}$$

The smallest possible value is $1 / (R + 1) = 0.048$. We combine the 3 seeds with Fisher's method. We also give a one-sided paired t-test (optimizer vs. control mean, 3 pairs), which has low power. We do the test on the test split and on the holdout split. Only the holdout result shows that the effect is a property of the selected samples and not of the search split.

## 3. Benchmark Results and Size-Matched Control Comparisons

### 3.1 Model 1 (Spiked Covariance)

**Table 2. Model 1 (Spiked Covariance): hardening results on the test split (mean ± std over 3 seeds).**

| Method | N (Sample Size) | AUC_all | AUC_gt | Best FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200.0 ± 0.0 | 0.556 ± 0.050 | 0.889 ± 0.027 | LinearSVC | 0.846 ± 0.093 | 0.467 ± 0.306 | No |
| Random Peeling | 126.7 ± 61.1 | 0.581 ± 0.052 | 0.872 ± 0.017 | LinearSVC | 0.790 ± 0.034 | 0.400 ± 0.200 | No |
| Simulated Annealing (SA) | 81.0 ± 53.7 | 0.540 ± 0.038 | 0.904 ± 0.002 | LinearSVC | 0.752 ± 0.099 | 0.333 ± 0.115 | No |
| SA Control (Random N_SA) | 81.0 ± 53.7 | 0.523 ± 0.015 | 0.868 ± 0.033 | LinearSVC | 0.760 ± 0.103 | 0.357 ± 0.112 | No |
| Genetic Algorithm (GA) | 50.0 ± 0.0 | 0.496 ± 0.056 | 0.905 ± 0.004 | LinearSVC | 0.698 ± 0.098 | 0.400 ± 0.200 | Yes |
| GA Control (Random N_GA) | 50.0 ± 0.0 | 0.524 ± 0.005 | 0.852 ± 0.038 | LinearSVC | 0.743 ± 0.062 | 0.367 ± 0.101 | No |

![Figure 1. Model 1 (Spiked Covariance): method comparison (test split). Hatched bars are the size-matched random controls. Red dashed line: 0.70 hardness threshold (0.90 for AUC_gt). Gray dotted line: N = 50 floor.](../output/phase_5_0_0/report_plots/model1_comparison.png)

**Table 3. Model 1 (Spiked Covariance): the same masks scored on the independent holdout split.**

| Method | N (Sample Size) | AUC_all | AUC_gt | Best FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200.0 ± 0.0 | 0.533 ± 0.063 | 0.894 ± 0.034 | LinearSVC | 0.854 ± 0.086 | 0.467 ± 0.306 | No |
| Random Peeling | 126.7 ± 61.1 | 0.532 ± 0.047 | 0.874 ± 0.028 | LinearSVC | 0.792 ± 0.056 | 0.400 ± 0.200 | No |
| Simulated Annealing (SA) | 81.0 ± 53.7 | 0.536 ± 0.032 | 0.878 ± 0.052 | LinearSVC | 0.784 ± 0.087 | 0.333 ± 0.115 | No |
| SA Control (Random N_SA) | 81.0 ± 53.7 | 0.530 ± 0.025 | 0.869 ± 0.053 | LinearSVC | 0.766 ± 0.117 | 0.357 ± 0.112 | No |
| Genetic Algorithm (GA) | 50.0 ± 0.0 | 0.513 ± 0.021 | 0.884 ± 0.022 | LinearSVC | 0.727 ± 0.096 | 0.400 ± 0.200 | No |
| GA Control (Random N_GA) | 50.0 ± 0.0 | 0.523 ± 0.004 | 0.856 ± 0.051 | LinearSVC | 0.748 ± 0.077 | 0.367 ± 0.101 | No |

Baseline (N = 200) gives AUC_all = 0.556 ± 0.050, AUC_AFTER_FS = 0.846 ± 0.093 (LinearSVC), and AUC_gt = 0.889 ± 0.027. AUC_gt is below the 0.90 floor at full N, so the calibration does not fully satisfy the $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$ target for this model. SA keeps N = 81.0 ± 53.7 and gives AUC_AFTER_FS = 0.752 (Hard: No). Its control gives 0.760 (Hard: No). GA keeps N = 50.0 ± 0.0 and gives AUC_AFTER_FS = 0.698 (Hard: Yes). Its control gives 0.743 (Hard: No). 

### 3.2 Model 2 (Madelon)

**Table 4. Model 2 (Madelon): hardening results on the test split (mean ± std over 3 seeds).**

| Method | N (Sample Size) | AUC_all | AUC_gt | Best FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 250.0 ± 0.0 | 0.678 ± 0.043 | 0.971 ± 0.008 | ANOVA | 0.940 ± 0.035 | 0.667 ± 0.115 | No |
| Random Peeling | 58.3 ± 14.4 | 0.589 ± 0.049 | 0.934 ± 0.003 | LinearSVC | 0.760 ± 0.046 | 0.200 ± 0.100 | No |
| Simulated Annealing (SA) | 118.0 ± 60.3 | 0.631 ± 0.086 | 0.955 ± 0.038 | LinearSVC | 0.820 ± 0.171 | 0.400 ± 0.173 | No |
| SA Control (Random N_SA) | 118.0 ± 60.3 | 0.627 ± 0.099 | 0.951 ± 0.037 | LinearSVC | 0.827 ± 0.128 | 0.347 ± 0.135 | No |
| Genetic Algorithm (GA) | 55.3 ± 7.6 | 0.556 ± 0.023 | 0.945 ± 0.025 | LinearSVC | 0.657 ± 0.052 | 0.167 ± 0.058 | Yes |
| GA Control (Random N_GA) | 55.3 ± 7.6 | 0.580 ± 0.045 | 0.936 ± 0.025 | LinearSVC | 0.770 ± 0.079 | 0.265 ± 0.075 | No |

![Figure 2. Model 2 (Madelon): method comparison (test split). Hatched bars are the size-matched random controls. Red dashed line: 0.70 hardness threshold (0.90 for AUC_gt). Gray dotted line: N = 50 floor.](../output/phase_5_0_0/report_plots/model2_comparison.png)

**Table 5. Model 2 (Madelon): the same masks scored on the independent holdout split.**

| Method | N (Sample Size) | AUC_all | AUC_gt | Best FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 250.0 ± 0.0 | 0.690 ± 0.041 | 0.978 ± 0.005 | ANOVA | 0.940 ± 0.032 | 0.667 ± 0.115 | No |
| Random Peeling | 58.3 ± 14.4 | 0.562 ± 0.018 | 0.953 ± 0.016 | ExtraTrees | 0.794 ± 0.017 | 0.233 ± 0.058 | No |
| Simulated Annealing (SA) | 118.0 ± 60.3 | 0.632 ± 0.116 | 0.962 ± 0.026 | LinearSVC | 0.834 ± 0.148 | 0.400 ± 0.173 | No |
| SA Control (Random N_SA) | 118.0 ± 60.3 | 0.644 ± 0.092 | 0.959 ± 0.021 | LinearSVC | 0.836 ± 0.123 | 0.347 ± 0.135 | No |
| Genetic Algorithm (GA) | 55.3 ± 7.6 | 0.555 ± 0.056 | 0.943 ± 0.022 | LinearSVC | 0.702 ± 0.021 | 0.167 ± 0.058 | No |
| GA Control (Random N_GA) | 55.3 ± 7.6 | 0.586 ± 0.051 | 0.946 ± 0.019 | LinearSVC | 0.788 ± 0.083 | 0.265 ± 0.075 | No |

Baseline (N = 250) gives AUC_all = 0.678 ± 0.043, AUC_AFTER_FS = 0.940 ± 0.035 (ANOVA), and AUC_gt = 0.971 ± 0.008. The GT signal is above the 0.90 floor, so the dataset starts easy for FS. SA keeps N = 118.0 ± 60.3 and gives AUC_AFTER_FS = 0.820 (Hard: No). Its control gives 0.827 (Hard: No). GA keeps N = 55.3 ± 7.6 and gives AUC_AFTER_FS = 0.657 (Hard: Yes). Its control gives 0.770 (Hard: No). 

### 3.3 Model 3 (Sparse Linear, signed beta)

**Table 6. Model 3 (Sparse Linear, signed beta): hardening results on the test split (mean ± std over 3 seeds).**

| Method | N (Sample Size) | AUC_all | AUC_gt | Best FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200.0 ± 0.0 | 0.600 ± 0.063 | 0.935 ± 0.007 | LinearSVC | 0.935 ± 0.007 | 1.000 ± 0.000 | No |
| Random Peeling | 160.0 ± 20.0 | 0.568 ± 0.043 | 0.927 ± 0.007 | LinearSVC | 0.927 ± 0.007 | 1.000 ± 0.000 | No |
| Simulated Annealing (SA) | 50.0 ± 0.0 | 0.539 ± 0.038 | 0.913 ± 0.015 | ExtraTrees | 0.534 ± 0.030 | 0.000 ± 0.000 | Yes |
| SA Control (Random N_SA) | 50.0 ± 0.0 | 0.529 ± 0.015 | 0.901 ± 0.005 | LinearSVC | 0.589 ± 0.028 | 0.180 ± 0.046 | Yes |
| Genetic Algorithm (GA) | 50.0 ± 0.0 | 0.533 ± 0.004 | 0.915 ± 0.005 | LinearSVC | 0.545 ± 0.062 | 0.067 ± 0.115 | Yes |
| GA Control (Random N_GA) | 50.0 ± 0.0 | 0.532 ± 0.017 | 0.894 ± 0.011 | ANOVA | 0.564 ± 0.003 | 0.150 ± 0.010 | No |

![Figure 3. Model 3 (Sparse Linear, signed beta): method comparison (test split). Hatched bars are the size-matched random controls. Red dashed line: 0.70 hardness threshold (0.90 for AUC_gt). Gray dotted line: N = 50 floor.](../output/phase_5_0_0/report_plots/model3_comparison.png)

**Table 7. Model 3 (Sparse Linear, signed beta): the same masks scored on the independent holdout split.**

| Method | N (Sample Size) | AUC_all | AUC_gt | Best FS_Selector | AUC_AFTER_FS | Recall_FS | Hard (seed-avg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200.0 ± 0.0 | 0.588 ± 0.055 | 0.928 ± 0.006 | LinearSVC | 0.928 ± 0.006 | 1.000 ± 0.000 | No |
| Random Peeling | 160.0 ± 20.0 | 0.587 ± 0.073 | 0.915 ± 0.009 | LinearSVC | 0.915 ± 0.009 | 1.000 ± 0.000 | No |
| Simulated Annealing (SA) | 50.0 ± 0.0 | 0.527 ± 0.051 | 0.889 ± 0.007 | LinearSVC | 0.534 ± 0.046 | 0.000 ± 0.000 | No |
| SA Control (Random N_SA) | 50.0 ± 0.0 | 0.533 ± 0.004 | 0.886 ± 0.003 | LinearSVC | 0.581 ± 0.025 | 0.180 ± 0.046 | No |
| Genetic Algorithm (GA) | 50.0 ± 0.0 | 0.508 ± 0.025 | 0.879 ± 0.029 | ANOVA | 0.527 ± 0.057 | 0.000 ± 0.000 | No |
| GA Control (Random N_GA) | 50.0 ± 0.0 | 0.536 ± 0.003 | 0.885 ± 0.004 | LinearSVC | 0.556 ± 0.009 | 0.130 ± 0.026 | No |

Baseline (N = 200) gives AUC_all = 0.600 ± 0.063, AUC_AFTER_FS = 0.935 ± 0.007 (LinearSVC), and AUC_gt = 0.935 ± 0.007. The GT signal is above the 0.90 floor, so the dataset starts easy for FS. SA keeps N = 50.0 ± 0.0 and gives AUC_AFTER_FS = 0.534 (Hard: Yes). Its control gives 0.589 (Hard: Yes). GA keeps N = 50.0 ± 0.0 and gives AUC_AFTER_FS = 0.545 (Hard: Yes). Its control gives 0.564 (Hard: No). 

### 3.4 Cross-track summary

**Table 8. Cross-track summary. Verdict: adversarial = significant on holdout; test-only = significant on test only; size = no significant difference from the control.**

| Track | Hard methods | Hard controls | GA N | Hard methods (holdout) | GA - control (holdout) | Fisher p (holdout) | Selection share of drop (holdout) | GA verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | Genetic Algorithm (GA) | none | 50 | none | -0.023 | 0.237 | 18% | size |
| Model 2 (Madelon) | Genetic Algorithm (GA) | none | 55 | none | -0.099 | 0.036 | 41% | adversarial |
| Model 3 (Sparse Linear, signed beta) | Simulated Annealing (SA), Genetic Algorithm (GA) | SA Control (Random N_SA) | 50 | none | -0.047 | 0.326 | 12% | size |

## 4. Diagnostic Analysis and Adversarial Proof

### 4.1 Optimizer vs. size-matched control

The tables below compare each optimizer with its own control. The statistic is the strongest-selector AUC_AFTER_FS (Section 2.4). Thus the values can be a little higher than the winner-selector values in Section 3. The column 'Ctrl feasible (in-loop)' gives the fraction of control masks that the in-loop cost function marks as feasible (all penalties zero). A high value means that random masks of that size already satisfy the hardening constraints.

**Table 9. Model 1 (Spiked Covariance): optimizer vs. size-matched control.**

| Optimizer vs. control | Split | AUC_AFTER_FS opt | AUC_AFTER_FS ctrl | Delta (opt - ctrl) | Mean z | Per-seed p | Fisher p | Paired t p | Ctrl feasible (in-loop) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SA vs. SA Control | test | 0.752 | 0.766 | -0.014 ± 0.025 | -0.35 | 0.286, 0.381, 0.667 | 0.513 | 0.216 | 2% |
| GA vs. GA Control | test | 0.698 | 0.748 | -0.050 ± 0.153 | -0.91 | 0.048, 0.381, 1.000 | 0.237 | 0.314 | 5% |
| SA vs. SA Control | holdout | 0.785 | 0.770 | 0.014 ± 0.031 | -0.19 | 0.143, 0.619, 0.810 | 0.509 | 0.745 | 2% |
| GA vs. GA Control | holdout | 0.727 | 0.750 | -0.023 ± 0.169 | -0.48 | 0.048, 0.381, 1.000 | 0.237 | 0.418 | 5% |

**Table 10. Model 2 (Madelon): optimizer vs. size-matched control.**

| Optimizer vs. control | Split | AUC_AFTER_FS opt | AUC_AFTER_FS ctrl | Delta (opt - ctrl) | Mean z | Per-seed p | Fisher p | Paired t p | Ctrl feasible (in-loop) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SA vs. SA Control | test | 0.820 | 0.847 | -0.027 ± 0.036 | -0.62 | 0.286, 0.143, 0.429 | 0.231 | 0.166 | 22% |
| GA vs. GA Control | test | 0.676 | 0.782 | -0.107 ± 0.106 | -2.29 | 0.048, 0.524, 0.048 | 0.036 | 0.112 | 27% |
| SA vs. SA Control | holdout | 0.836 | 0.852 | -0.016 ± 0.024 | -0.37 | 0.714, 0.238, 0.238 | 0.379 | 0.184 | 22% |
| GA vs. GA Control | holdout | 0.702 | 0.800 | -0.099 ± 0.104 | -2.23 | 0.048, 0.524, 0.048 | 0.036 | 0.122 | 27% |

**Table 11. Model 3 (Sparse Linear, signed beta): optimizer vs. size-matched control.**

| Optimizer vs. control | Split | AUC_AFTER_FS opt | AUC_AFTER_FS ctrl | Delta (opt - ctrl) | Mean z | Per-seed p | Fisher p | Paired t p | Ctrl feasible (in-loop) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SA vs. SA Control | test | 0.550 | 0.613 | -0.062 ± 0.030 | -0.89 | 0.381, 0.238, 0.143 | 0.192 | 0.035 | 52% |
| GA vs. GA Control | test | 0.555 | 0.593 | -0.038 ± 0.056 | -0.58 | 0.095, 0.238, 0.667 | 0.211 | 0.181 | 43% |
| SA vs. SA Control | holdout | 0.552 | 0.614 | -0.061 ± 0.037 | -1.00 | 0.524, 0.238, 0.048 | 0.114 | 0.052 | 52% |
| GA vs. GA Control | holdout | 0.545 | 0.592 | -0.047 ± 0.043 | -0.68 | 0.143, 0.571, 0.381 | 0.326 | 0.100 | 43% |

![Figure 4. Optimizer mask (star: test split, plus: holdout split) vs. the 20 size-matched random masks (gray) per seed. A star below the gray cloud means that the optimizer found samples that are harder than random samples of the same size.](../output/phase_5_0_0/report_plots/adversarial_proof.png)

### 4.2 Drop decomposition: sample size vs. sample selection

We split the drop in strongest-selector AUC_AFTER_FS from Baseline to the optimizer into two parts. The size effect is the drop that random samples of the same size give. The selection effect is the additional drop that the optimizer's choice of samples gives:

$$\underbrace{A_{\mathrm{base}} - A_{\mathrm{opt}}}_{\text{total drop}} = \underbrace{\left(A_{\mathrm{base}} - A_{\mathrm{ctrl}}\right)}_{\text{size effect}} + \underbrace{\left(A_{\mathrm{ctrl}} - A_{\mathrm{opt}}\right)}_{\text{selection effect}}, \qquad \text{selection share} = \frac{A_{\mathrm{ctrl}} - A_{\mathrm{opt}}}{A_{\mathrm{base}} - A_{\mathrm{opt}}}$$

Here $A$ is the strongest-selector AUC_AFTER_FS, averaged over the seeds.

**Table 12. Model 1 (Spiked Covariance): AUC_AFTER_FS drop decomposition (seed means).**

| Optimizer | Split | Baseline | Control | Optimizer AUC | Total drop | Size effect | Selection effect | Selection share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SA | test | 0.852 | 0.766 | 0.752 | +0.101 | +0.087 | +0.014 | 14% |
| GA | test | 0.852 | 0.748 | 0.698 | +0.155 | +0.104 | +0.050 | 32% |
| SA | holdout | 0.854 | 0.770 | 0.785 | +0.069 | +0.083 | -0.014 | -21% |
| GA | holdout | 0.854 | 0.750 | 0.727 | +0.126 | +0.103 | +0.023 | 18% |

**Table 13. Model 2 (Madelon): AUC_AFTER_FS drop decomposition (seed means).**

| Optimizer | Split | Baseline | Control | Optimizer AUC | Total drop | Size effect | Selection effect | Selection share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SA | test | 0.941 | 0.847 | 0.820 | +0.121 | +0.094 | +0.027 | 22% |
| GA | test | 0.941 | 0.782 | 0.676 | +0.266 | +0.159 | +0.107 | 40% |
| SA | holdout | 0.943 | 0.852 | 0.836 | +0.107 | +0.091 | +0.016 | 15% |
| GA | holdout | 0.943 | 0.800 | 0.702 | +0.241 | +0.142 | +0.099 | 41% |

**Table 14. Model 3 (Sparse Linear, signed beta): AUC_AFTER_FS drop decomposition (seed means).**

| Optimizer | Split | Baseline | Control | Optimizer AUC | Total drop | Size effect | Selection effect | Selection share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SA | test | 0.935 | 0.613 | 0.550 | +0.384 | +0.322 | +0.062 | 16% |
| GA | test | 0.935 | 0.593 | 0.555 | +0.380 | +0.342 | +0.038 | 10% |
| SA | holdout | 0.928 | 0.614 | 0.552 | +0.376 | +0.315 | +0.061 | 16% |
| GA | holdout | 0.928 | 0.592 | 0.545 | +0.383 | +0.336 | +0.047 | 12% |

### 4.3 Per-seed detail for GA

**Table 15. Model 1 (Spiked Covariance): per-seed GA detail with its matched control (strongest selector; p = one-sided empirical p-value).**

| Seed | Baseline AUC_all | GA N | GA AUC_all | GA AUC_gt | GA AUC_AFTER_FS (test) | Control AUC_AFTER_FS (test) | p (test) | GA AUC_AFTER_FS (holdout) | Control AUC_AFTER_FS (holdout) | p (holdout) | GA Recall_FS (max) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 0.520 | 50 | 0.445 | 0.903 | 0.586 | 0.807 | 0.048 | 0.640 | 0.833 | 0.048 | 0.20 |
| 43 | 0.535 | 50 | 0.556 | 0.910 | 0.739 | 0.742 | 0.381 | 0.713 | 0.734 | 0.381 | 0.40 |
| 44 | 0.613 | 50 | 0.487 | 0.903 | 0.769 | 0.695 | 1.000 | 0.830 | 0.684 | 1.000 | 0.60 |

**Table 16. Model 2 (Madelon): per-seed GA detail with its matched control (strongest selector; p = one-sided empirical p-value).**

| Seed | Baseline AUC_all | GA N | GA AUC_all | GA AUC_gt | GA AUC_AFTER_FS (test) | Control AUC_AFTER_FS (test) | p (test) | GA AUC_AFTER_FS (holdout) | Control AUC_AFTER_FS (holdout) | p (holdout) | GA Recall_FS (max) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 0.704 | 52 | 0.535 | 0.960 | 0.673 | 0.817 | 0.048 | 0.712 | 0.803 | 0.048 | 0.20 |
| 43 | 0.628 | 50 | 0.581 | 0.915 | 0.707 | 0.694 | 0.524 | 0.716 | 0.714 | 0.524 | 0.20 |
| 44 | 0.701 | 64 | 0.550 | 0.958 | 0.647 | 0.836 | 0.048 | 0.677 | 0.884 | 0.048 | 0.20 |

**Table 17. Model 3 (Sparse Linear, signed beta): per-seed GA detail with its matched control (strongest selector; p = one-sided empirical p-value).**

| Seed | Baseline AUC_all | GA N | GA AUC_all | GA AUC_gt | GA AUC_AFTER_FS (test) | Control AUC_AFTER_FS (test) | p (test) | GA AUC_AFTER_FS (holdout) | Control AUC_AFTER_FS (holdout) | p (holdout) | GA Recall_FS (max) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 42 | 0.564 | 50 | 0.529 | 0.918 | 0.511 | 0.592 | 0.095 | 0.510 | 0.602 | 0.143 | 0.00 |
| 43 | 0.564 | 50 | 0.533 | 0.917 | 0.538 | 0.596 | 0.238 | 0.580 | 0.588 | 0.571 | 0.00 |
| 44 | 0.673 | 50 | 0.537 | 0.909 | 0.616 | 0.590 | 0.667 | 0.545 | 0.586 | 0.381 | 0.20 |

### 4.4 Does GA achieve a significant drop compared to its size-matched control?

**Model 1 (Spiked Covariance).** GA vs. control: delta = -0.050 on test (Fisher p = 0.237, paired t p = 0.314) and -0.023 on holdout (Fisher p = 0.237, paired t p = 0.418). No. The GA subset is not significantly harder than random subsets of the same size. On holdout, the size effect is +0.103 and the selection effect is +0.023. GA finds a feasible mask (all in-loop penalties zero) on 3 of 3 seeds and SA on 2 of 3 seeds. 5% of the GA control masks pass the in-loop constraints. SA vs. control: delta = -0.014 on test (Fisher p = 0.513) and +0.014 on holdout (Fisher p = 0.509); verdict: size.

**Model 2 (Madelon).** GA vs. control: delta = -0.107 on test (Fisher p = 0.036, paired t p = 0.112) and -0.099 on holdout (Fisher p = 0.036, paired t p = 0.122). Yes. GA selects samples that are harder than random samples of the same size, and the effect transfers to data that the search never saw. The evidence is moderate: on 2 of 3 seeds the GA mask is below all 20 control masks, but the paired t-test is not significant at 0.05 with 3 seeds. On holdout, the size effect is +0.142 and the selection effect is +0.099. GA finds a feasible mask (all in-loop penalties zero) on 3 of 3 seeds and SA on 1 of 3 seeds. 27% of the GA control masks pass the in-loop constraints. SA vs. control: delta = -0.027 on test (Fisher p = 0.231) and -0.016 on holdout (Fisher p = 0.379); verdict: size.

**Model 3 (Sparse Linear, signed beta).** GA vs. control: delta = -0.038 on test (Fisher p = 0.211, paired t p = 0.181) and -0.047 on holdout (Fisher p = 0.326, paired t p = 0.100). No. The GA subset is not significantly harder than random subsets of the same size. On holdout, the size effect is +0.336 and the selection effect is +0.047. GA finds a feasible mask (all in-loop penalties zero) on 3 of 3 seeds and SA on 3 of 3 seeds. 43% of the GA control masks pass the in-loop constraints. Note: for SA on the test split, the paired t-test is significant (p = 0.035) but Fisher's test is not. The SA mask is a little harder than the control on every seed, but it is never far below the control distribution. SA vs. control: delta = -0.062 on test (Fisher p = 0.192) and -0.061 on holdout (Fisher p = 0.114); verdict: size.

**Statistical power.** With 3 seeds, the paired t-test has low power, and the per-seed empirical p-value cannot go below 0.048. Fisher's method combines the per-seed evidence and is the main test in this report. Its smallest possible value here is 0.006.

### 4.5 What the optimizer adds when the drop is a size effect: GT preservation

**Table 18. Oracle AUC_gt of the optimizer mask vs. its size-matched control (test split, mean ± std over 3 seeds).**

| Track | Optimizer | N | AUC_gt optimizer | AUC_gt control | Ctrl feasible (in-loop) | Hard: optimizer / control |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | SA | 81 | 0.904 ± 0.002 | 0.868 ± 0.033 | 2% | No / No |
| Model 1 (Spiked Covariance) | GA | 50 | 0.905 ± 0.004 | 0.852 ± 0.038 | 5% | Yes / No |
| Model 2 (Madelon) | SA | 118 | 0.955 ± 0.038 | 0.951 ± 0.037 | 22% | No / No |
| Model 2 (Madelon) | GA | 55 | 0.945 ± 0.025 | 0.936 ± 0.025 | 27% | Yes / No |
| Model 3 (Sparse Linear, signed beta) | SA | 50 | 0.913 ± 0.015 | 0.901 ± 0.005 | 52% | Yes / Yes |
| Model 3 (Sparse Linear, signed beta) | GA | 50 | 0.915 ± 0.005 | 0.894 ± 0.011 | 43% | Yes / No |

A random subset of the pool removes FS signal, but it also removes GT signal. The cost function penalizes $\mathrm{AUC}_{\mathrm{gt}} < 0.90$ (gt_penalty), so SA and GA keep subsets in which the GT is still learnable. The controls have no such constraint. Their AUC_gt is lower than the optimizer's in 6 of 6 rows of the table above. Thus, where the AUC_AFTER_FS advantage over the control is not significant, the optimizer still adds value: it reaches the same hardness as random sampling and keeps the GT signal. This is the dual-constraint property that a benchmark dataset needs. The low in-loop feasibility of the controls shows how often random sampling alone fails one of the constraints.

### 4.6 Impact of STG sign interference on Sparse Linear Model recovery

**Table 19. Model 3 Baseline (full pool, N = 200): unsigned vs. signed beta*, same seeds (the sign draw shifts the noise draw, so the datasets are not identical; mean ± std over 3 seeds).**

| Model 3 baseline | AUC_all | AUC_gt | Recall ANOVA | AUC_AFTER_FS ANOVA | Recall ExtraTrees | AUC_AFTER_FS ExtraTrees | Recall LinearSVC | AUC_AFTER_FS LinearSVC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unsigned ($\beta^*_j = +1$) | 0.555 ± 0.039 | 0.924 ± 0.009 | 0.933 ± 0.115 | 0.906 ± 0.028 | 0.800 ± 0.000 | 0.865 ± 0.034 | 1.000 ± 0.000 | 0.924 ± 0.009 |
| Signed ($\beta^*_j \in \{-1, +1\}$) | 0.600 ± 0.063 | 0.935 ± 0.007 | 0.933 ± 0.115 | 0.911 ± 0.045 | 0.800 ± 0.200 | 0.853 ± 0.088 | 1.000 ± 0.000 | 0.935 ± 0.007 |

The signed coefficients do not make FS recovery harder at full N. In Model 3, the features are independent and have unit variance. The correlation of feature $j$ with the latent score $y^* = X\beta^* + \varepsilon$ is:

$$\mathrm{corr}\left(x_j, y^*\right) = \frac{\beta^*_j}{\mathrm{std}(y^*)}$$

Its magnitude does not depend on the sign of $\beta^*_j$. Thus marginal selectors (ANOVA) and the linear L1 selector see the same signal strength for each active feature.

The theory gives the same result. For sparse PCA, Brennan, Bresler and Huleihel (2018) show that a bias in the sign pattern of the planted vector changes the difficulty through a 'sum test'. If most nonzero entries of the planted vector have the same sign, a test that sums all entries of the empirical covariance detects the signal at a spike strength of about $\theta \approx \sqrt{N} / k$ (their Appendix A.2). If the signs are balanced, the sum test fails. The sum test is better than the efficient SDP test only when $k \gg \sqrt{N}$. In our setting, $k = 5$ and $k / \sqrt{N}$ = 0.35 to 0.71 (Table in Section 5.2), so the sum test is weaker than the SDP test with or without balanced signs. The same applies to Model 3: with all $\beta^*_j = +1$, the sum of all $P$ features $S = \sum_{j=1}^{P} x_j$ correlates with $y^*$ at only:

$$\mathrm{corr}\left(S, y^*\right) = \sqrt{\frac{k}{P\left(1 + 1/\mathrm{SNR}^2\right)}} = 0.030$$

No selector can use a correlation this small.

Sign interference becomes important when active features are correlated. Then features with opposite signs can cancel in the marginal statistics. Model 1 has correlated active features (shared latent spikes), and its spike vectors come from a random orthonormal basis, so their signs are already mixed. Model 3 has independent features. To create real sign interference in Model 3, the next phase must add correlation between the active features (for example, a Toeplitz block on the GT columns).

## 5. Theoretical Synthesis and Complexity Bounds

### 5.1 Statistical and computational thresholds

Brennan, Bresler and Huleihel (2018, Section 3) classify each planted sparse problem into three regimes. In the easy regime, a polynomial-time algorithm solves the task. In the hard regime, the planted clique conjecture implies that no polynomial-time algorithm solves the task, but an inefficient algorithm does. In the impossible regime, the task is information-theoretically impossible. In this report, the 'HH regime' is their hard regime. A good benchmark dataset for FS sits in this regime: the GT is still present ($\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$), but efficient selectors cannot find it ($\mathrm{AUC}_{\mathrm{AFTER\_FS}} \le 0.70$).

### 5.2 Model 1 and the planted clique lower bound

Model 1 is a sparse spiked-covariance model. Berthet and Rigollet (2013) study the detection version of sparse PCA: decide if the data has a $k$-sparse direction $v$ with variance $1 + \theta$. Over all tests, the optimal detection level is (their Corollary 4):

$$\theta^* = \sqrt{\frac{k \log d}{n}}$$

An SDP relaxation detects the spike in polynomial time at the level of their Theorem 5. With a reduction from planted clique, they show that no randomized polynomial-time test detects much below it (their Corollary 9, for any $\alpha < 2$):

$$\sqrt{\frac{k^{\alpha}}{n}} \le \theta^{\circ} \le \sqrt{\frac{k^2 \log d}{n}}$$

Their conclusion: 'the price to pay for using randomized polynomial time tests for the sparse detection problem is essentially of order $\sqrt{k}$'. Brennan et al. (2018, Figure 2, Type II) give the same three regimes for $d = \Theta(n)$ and $k \ll \sqrt{n}$ (log factors omitted):

$$\underbrace{\theta \ll \sqrt{k/n}}_{\text{impossible}}, \qquad \underbrace{\sqrt{k/n} \lesssim \theta \ll \sqrt{k^2/n}}_{\text{hard}}, \qquad \underbrace{\theta \gtrsim \sqrt{k^2/n}}_{\text{easy}}$$

The next table gives these scales for $k = 5$ and $p = 5000$. Constants and log factors are omitted, so only the order of magnitude is meaningful.

**Table 20. Sparse PCA spike-strength scales at the full pool (N = 200) and at the N = 50 floor (k = 5, p = 5000). Sources: Berthet and Rigollet (2013), Corollary 4 and Theorem 5; Brennan et al. (2018), Appendix A.2.**

| N | $k / \sqrt{N}$ | Statistical $\sqrt{k \log p / N}$ | Poly-time (SDP) $\sqrt{k^2 \log p / N}$ | Sum test $\sqrt{N} / k$ (biased spike only) |
| :--- | :--- | :--- | :--- | :--- |
| 200 | 0.35 | 0.46 | 1.03 | 2.83 |
| 50 | 0.71 | 0.92 | 2.06 | 1.41 |

A decrease from N = 200 to N = 50 doubles both required spike strengths. The poly-time requirement is always $\sqrt{k} = 2.2$ times the statistical requirement. Thus, for a fixed spike strength, a smaller N first crosses the poly-time threshold and only later the statistical threshold. The interval between the two crossings is the hard regime. Each decrease in N moves Model 1 toward it, before any sample selection. The size effect in Section 4.2 measures this movement directly.

**Limits of this link.** (1) The results are asymptotic; the papers give no numerical thresholds for N = 50 to 200. (2) They are about detection of the spike, not about support recovery or classification of a label. In Model 1, y depends on the latent factors, and FS must recover the support of the spikes. (3) Berthet and Rigollet assume the sparse regime $k \le d^{0.49}$ and $n < d$; Brennan et al. use $d = \Theta(n)$. Model 1 has $d = 5000 \gg N$, and $k / \sqrt{N}$ is 0.35 to 0.71, near the boundary of the $k \ll \sqrt{n}$ regime. (4) Model 1 has 5 spikes, not one. Thus the bounds explain the direction of the size effect, not its exact size.

### 5.3 Model 3 and sparse linear regression

The two papers above do not treat sparse linear regression. Brennan et al. (2018) cite Zhang, Wainwright and Jordan (2014) for lower bounds on polynomial-time algorithms for sparse linear regression, but this report does not use that paper directly. The following sample-size scales come from Wainwright (2009) and are **not checked against the source papers** for this report:

$$N_{\mathrm{IT}} \approx \frac{k \log(p / k)}{\log(1 + \mathrm{SNR})} \approx 25, \qquad N_{\mathrm{Lasso}} \approx 2k \log(p - k) \approx 85 \qquad (k = 5,\; p = 5000,\; \mathrm{SNR} = 3)$$

If these scales are correct, the N = 50 floor is between the two, and N = 50 is in the hard regime for Model 3 before any sample selection. This agrees with two results: 43-52% of the random masks with N = 50 already pass all in-loop constraints, and size causes most of the drop for Model 3 (Section 4.2). The binary labels (median split) remove more information, so the real thresholds are higher than these values for continuous $y$.

### 5.4 Model 2 and hypercube (parity-like) structure

Madelon puts each class on vertices of a hypercube in the GT dimensions. The class depends on a joint pattern of the GT features, as in sparse parity. For $k$-sparse parity, statistical-query methods (which include marginal and correlation tests) need on the order of $p^k$ operations (Kearns, 1998; Blum et al., 2003; **not checked against the source papers** for this report). ANOVA and LinearSVC use first-order signal. ExtraTrees importance can use interactions, but at k = |GT| it also ranks features mostly by their first-order (marginal) signal. A sample subset can remove the marginal signal of the GT features and keep their joint signal. The oracle classifier uses the joint signal, so AUC_gt stays high. This is a mechanism for true adversarial selection that does not depend on sample size. It agrees with the result that Model 2 shows the largest selection effect.

### 5.5 Limits of the theoretical link

The lower bounds above apply to random samples from the model. The size-matched controls are such random samples, so the bounds explain the size effect. The SA and GA masks are not random: they are adversarial and chosen with labels. The two papers in `parpers/` do not treat adversarially selected subsets, and we do not know of a lower bound that applies to them. The selection effect in Section 4 is an empirical result, not a consequence of these bounds.

## 6. Conclusions and Next Steps

### 6.1 Conclusions

- **Model 1 (Spiked Covariance):** the GA collapse is sample-size degradation (no significant difference from the size-matched control). Selection share of the holdout drop: 18%.
- **Model 2 (Madelon):** the GA collapse is true adversarial selection (significant on the unseen holdout split). Selection share of the holdout drop: 41%.
- **Model 3 (Sparse Linear, signed beta):** the GA collapse is sample-size degradation (no significant difference from the size-matched control). Selection share of the holdout drop: 12%.
- **Hardness is marginal on new data.** No hardening method satisfies the full Hard criterion on the holdout split. The GA mask on holdout: Model 1: $\mathrm{AUC}_{\mathrm{AFTER\_FS}} = 0.727 > 0.70$, $\mathrm{AUC}_{\mathrm{gt}} = 0.884 < 0.90$; Model 2: $\mathrm{AUC}_{\mathrm{AFTER\_FS}} = 0.702 > 0.70$; Model 3: $\mathrm{AUC}_{\mathrm{gt}} = 0.879 < 0.90$. The search enforces all constraints on the test split only, including the $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$ floor. Thus the margins on the test split are partly fitted to that split, and the dataset is only marginally Hard on new data.
- **The N = 50 floor is a strong source of hardness by itself.** Compare each optimizer with its size-matched control before you claim that a hardening method is effective. The controls in this report make this comparison for all methods.
- **Signed coefficients (STG style) do not change Model 3 difficulty** while the features are independent (Section 4.6).
- **The holdout split is necessary.** The search optimizes the test-split AUC, so test-split results alone overestimate the selection effect when the advantage does not transfer.

### 6.2 Next steps

- **Make the cost function control-aware.** Report hardness relative to random masks of the same size, so that the optimizer gets credit only for the selection effect. (This report keeps the Report 4 cost function unchanged.)
- **Add a validation split to the search loop.** Optimize on one split and keep the test split for scoring only, so that the reported AUC is not the optimized quantity. Add a safety margin to the constraints (for example, $\mathrm{AUC}_{\mathrm{gt}} \ge 0.92$ in the search) so that the $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$ floor also holds on new data.
- **Increase the number of seeds** (for example, 10) and the number of controls (for example, 100). This gives more power to the paired test and a smaller minimum empirical p-value.
- **Add correlation between the active features of Model 3** to create real sign interference (Section 4.6).
- **Map the size effect directly.** Score random masks at N = 50, 75, 100, 150 to find where each model enters the HH regime without any selection.

### 6.3 Reproducibility

- Runner: `run_phase_5_0_0_benchmark.py --model {model1,model2,model3}` (launch script: `run_phase500.sh`). Report builder: `build_report_5_0_0.py`.
- Run directory (model1): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/phase_5_0_0/model1/2026-10-07_00-13-36`
- Run directory (model2): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/phase_5_0_0/model2/2026-10-07_00-13-36`
- Run directory (model3): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/phase_5_0_0/model3/2026-10-07_00-13-36`
- Run directory (model3_unsigned): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/phase_5_0_0/model3_unsigned_ablation/2026-10-07_00-13-36`

### References

Checked against the PDFs in `parpers/`:

- Berthet, Q., and Rigollet, P. (2013). Complexity theoretic lower bounds for sparse principal component detection. COLT 2013, JMLR W&CP 30:1046-1066.
- Brennan, M., Bresler, G., and Huleihel, W. (2018). Reducibility and computational lower bounds for problems with planted sparse structure. COLT 2018, PMLR 75:1-119.

Cited from the bibliography of Brennan et al. (2018); content not checked:

- Zhang, Y., Wainwright, M. J., and Jordan, M. I. (2014). Lower bounds on the performance of polynomial-time algorithms for sparse linear regression. COLT 2014, 921-948.

Not checked against the source papers for this report:

- Blum, A., Kalai, A., and Wasserman, H. (2003). Noise-tolerant learning, the parity problem, and the statistical query model. JACM.
- Kearns, M. (1998). Efficient noise-tolerant learning from statistical queries. JACM.
- Wainwright, M. J. (2009a). Sharp thresholds for high-dimensional and noisy sparsity recovery using L1-constrained quadratic programming (Lasso). IEEE Trans. Inf. Theory.
- Wainwright, M. J. (2009b). Information-theoretic limits on sparsity recovery in the high-dimensional and noisy setting. IEEE Trans. Inf. Theory.
- Yamada, Y., Lindenbaum, O., Negahban, S., and Kluger, Y. (2020). Feature selection using stochastic gates. ICML.
