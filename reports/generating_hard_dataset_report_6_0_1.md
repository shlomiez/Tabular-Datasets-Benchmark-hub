# Report 6.0.1: Continuous Sample Gating, a Complete Cost-Function Comparison, Phase Transitions and Real-World Hardening

Phase 6.0.1 extends Report 6.0.0. All Phase 6.0.0 runs are reused unchanged. New: (i) the legacy cost function of Reports 4 and 5 (+selected_N) as a third cost arm for every method, Sample STG included, on synthetic and real data; (ii) Model 3 (sparse linear, signed beta) from Report 5 under all three costs.

## 1. Executive Summary and Innovations of Phase 6.0.1

### 1.1 What is new

- **Continuous Sample STG (new optimizer, Phase 6.0.0).** One stochastic gate per training sample, trained by gradient descent on a differentiable surrogate of the hardening cost. The true ExtraTrees cost is used only to pick the final mask (Section 2.2).
- **Three cost functions, side by side (6.0.1).** $\mathrm{Cost}_1$ (size-neutral), $\mathrm{Cost}_2$ (reward of 0.5 per kept sample) and the legacy Report 4 / 5 cost ($+\text{selected\_N}$), each with Peeling, SA, GA and STG and 20 size-matched controls per method.
- **Model 3 (6.0.1).** The sparse linear model with signed coefficients of Report 5 is now part of the Phase 6 benchmark, under all three costs.
- **Reproduction check (6.0.1).** The legacy arm re-runs SA, GA and Peeling with the Report 5 evaluator, seeds and random streams. Kept N is identical and every AUC agrees within 3e-05 (ExtraTrees thread order), so Report 5 is reproduced inside the Phase 6 harness.
- **Madelon phase diagram (6.0.0).** 32 cells (class_sep x n_informative) plus 57 one-factor cells, 3 seeds each.
- **Real-world benchmark.** RELATHE, PCMAC and BASEHOCK with a Pseudo-GT of k = 10 or 20 features, now under $\mathrm{Cost}_1$ and the legacy cost.

### 1.2 Key results

- **STG is the only method that is adversarial under every cost.** It is adversarial (harder than random subsets of the same size, on the unseen holdout split) in 8 of 9 synthetic track x cost cases. SA is adversarial only once (Model 3, $\mathrm{Cost}_1$), GA only on Madelon with $\mathrm{Cost}_2$ (holdout Fisher p = 0.039).
- **The legacy cost gives the first Hard holdout results, but only at N = 50.** With $+\text{selected\_N}$ every optimizer goes to the N = 50 floor, STG included (N = 54 / 50 / 69 on Models 1 / 2 / 3). On Madelon, the legacy STG mask is **Hard on test and on holdout**: holdout $\mathrm{AUC}_{\mathrm{all}}$ = 0.567, $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ = 0.562, $\mathrm{AUC}_{\mathrm{gt}}$ = 0.950. Random masks of the same size reach 0.800 (Fisher p = 0.006), so this is selection, not only small size. The mask is Hard on holdout in each of the 3 seeds (strongest selector at most 0.62). No earlier method or report reached the Hard criterion on holdout.
- **Real data: legacy STG is Hard on holdout in 4 of 6 dataset x k cases** (BASEHOCK and PCMAC, k = 10 and 20), again at N = 50 and again adversarial against size-matched controls. RELATHE still fails because its Pseudo-GT is below the 0.85 floor.
- **The trade-off.** The size-neutral costs keep 2 to 3.5 times more samples (STG: about 146 / 171 / 160 of the pools) and give a larger selection share of the drop (83 to 94% for STG, against 23 to 62% with the legacy cost), but no mask is fully Hard. The in-loop FS check uses ANOVA only, and LinearSVC still recovers the signal (Section 3.5). The legacy cost reaches Hard by combining real adversarial selection with the small-sample effect of N = 50.
- **Model 3 is the most size-driven model.** With the legacy cost, SA and GA are Hard on test at N = 50, but random masks of the same size are almost as hard (verdict: size), as in Report 5. Without the size pressure, STG still lowers holdout $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ from 0.928 to 0.742 at N = 160, against 0.915 for random masks (Fisher p = 0.026).
- **Phase transition (Madelon, 6.0.0).** The hardening window is mainly at low separation: 5 of 8 cells with class_sep <= 1.0 are in the 'adversarial window', against 7 of 24 cells with class_sep >= 1.2. A larger pool (500 samples) opens the window again.

### 1.3 Answer to the STG proposal

The idea works and we implemented it (`src/sample_gating.py`). One change was needed: the gates cannot learn from the true cost, because ExtraTrees and AUC have no gradient. The gates therefore learn from a closed-form, sample-weighted kernel ridge surrogate of the same cost, and every candidate mask is re-scored with the true cost. STG is also cheap: about 43 true-cost evaluations and 40 to 95 seconds per seed, against 1000 evaluations (SA) and 2050 (GA) and 400 to 940 seconds each.

## 2. Mathematical Framework and Algorithms

### 2.1 Cost functions without the sample-size bias

All Phase 6 searches minimize a member of one cost family (`build_cost_evaluator` in `src/sample_gating.py`). The four penalty terms are the Report 4 terms and stay unchanged. For a sample mask $w \in \{0, 1\}^{N_{\mathrm{pool}}}$ with $\text{selected\_N} = \sum_i w_i$:

$$\text{hardness\_penalty} = 1000 \cdot \max\left(0,\; \max(\mathrm{AUC}_{\mathrm{all}}, \mathrm{AUC}_{\mathrm{AFTER\_FS}}) - 0.70\right)$$

$$\text{gt\_penalty} = 1000 \cdot \max\left(0,\; 0.90 - \mathrm{AUC}_{\mathrm{gt}}\right), \quad \text{size\_penalty} = 1000 \cdot \max\left(0,\; 50 - \text{selected\_N}\right)$$

$$\text{balance\_penalty} = 1000 \cdot \max\left(0,\; 0.40 - \text{minority\_ratio}\right)$$

$$\mathrm{Cost}_1(w) = \text{hardness\_penalty} + \text{gt\_penalty} + \text{size\_penalty} + \text{balance\_penalty}$$

$$\mathrm{Cost}_2(w) = -\lambda_{\mathrm{size}} \cdot \text{selected\_N} + \mathrm{Cost}_1(w), \quad \lambda_{\mathrm{size}} = 0.5$$

$$\mathrm{Cost}_{\mathrm{legacy}}(w) = +\text{selected\_N} + \mathrm{Cost}_1(w)$$

The legacy cost is the Report 4 / 5 cost (`build_subset_evaluator`, unchanged), so every removed sample lowered the cost by 1. In Phase 6.0.1 it is a third arm of the same benchmark: all methods, Sample STG included, run under all three costs. For STG the legacy cost is the size weight $\lambda_{\mathrm{size}} = -1$ in the loss below, so the gates are pushed to close. Under $\mathrm{Cost}_1$ all feasible masks have cost 0, so the search has no reason to remove more samples once the constraints hold. Under $\mathrm{Cost}_2$ every kept sample is worth 0.5. This is small next to the penalties: one AUC point above the threshold (0.01) costs 10, the same as 20 samples. For Part C the oracle floor is 0.85 (Pseudo-GT) instead of 0.90.

**Calibration.** For $\lambda_{\mathrm{size}}$ we ran GA (30 x 20) and STG with $\lambda_{\mathrm{size}} \in \{0.1, 0.25, 0.5\}$ on seed 41, which is not an evaluation seed (Appendix A). The kept N grows with $\lambda_{\mathrm{size}}$, and the in-loop feasibility at 0.5 is not lower than at 0.1. We therefore use the largest value of the range, 0.5.

### 2.2 Continuous Sample STG

**Idea.** We relax the binary mask with one stochastic gate per training sample. This is the construction of the Probabilistic Robust AutoEncoder (Lindenbaum, Aizenbud and Kluger, Eq. 2), which uses STG gates (Yamada et al., 2020) to drop outlier samples from an autoencoder loss. Here the gates drop samples from the training set of a classifier:

$$z_i = \max\left(0,\; \min\left(1,\; \mu_i + \epsilon_i\right)\right), \quad \epsilon_i \sim N(0, \sigma^{2}), \quad \sigma = 0.5$$

The expected number of open gates is differentiable in closed form ($\Phi$ is the standard normal CDF):

$$\mathrm{E}\left[\| z \|_0\right] = \sum_{i} P(z_i > 0) = \sum_{i} \Phi(\mu_i / \sigma)$$

**The problem: the true cost has no gradient.** $\mathrm{AUC}_{\mathrm{all}}$, $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ and $\mathrm{AUC}_{\mathrm{gt}}$ come from ExtraTrees trained on the selected samples. Tree training is not differentiable in the sample weights, and AUC is a step function. We therefore train the gates on a differentiable **surrogate of the same cost**, and we use the true cost only to choose the final mask.

**Surrogate classifier.** A sample-weighted kernel ridge classifier has a closed-form solution, so its test scores are a smooth function of $z$:

$$c(z) = \left(Z K + a I\right)^{-1} Z y, \quad f(x) = k(x)^{T} c(z), \quad Z = \mathrm{diag}(z), \; y_i \in \{-1, +1\}$$

A gate $z_i = 0$ removes sample $i$ exactly ($c_i = 0$), so the surrogate moves continuously between real sub-samples. We use three kernels, one for each AUC in the cost: a linear kernel on all P features ($\mathrm{sAUC}_{\mathrm{all}}$), an RBF kernel on the GT columns ($\mathrm{sAUC}_{\mathrm{gt}}$), and an RBF kernel on a soft top-k ANOVA selection ($\mathrm{sAUC}_{\mathrm{FS}}$). The soft selection gives feature $j$ the weight

$$a_j(z) = \mathrm{sigmoid}\left(\frac{F_j(z) - F_{(k)}}{t_F}\right), \quad F_j(z) = \frac{\left(m_{1j}(z) - m_{0j}(z)\right)^{2}}{v_j(z)}$$

where $m_{1j}, m_{0j}, v_j$ are the $z$-weighted class means and pooled variance of feature $j$, and $F_{(k)}$ is the k-th largest score. The gradient therefore also flows through which features the FS step picks. The AUC on the test split is replaced by its pairwise-sigmoid relaxation, with standardized scores $s$ and $t = 0.25$:

$$\mathrm{sAUC} = \frac{1}{n_{+} n_{-}} \sum_{p, n} \mathrm{sigmoid}\left(\frac{s_p - s_n}{t}\right)$$

**Loss.** The loss copies the hinge structure of the cost, with small safety margins because the surrogate and the trees do not agree exactly:

$$L(\mu) = \mathrm{E}_{\epsilon}\left[1000 \cdot \max(0, \max(\mathrm{sAUC}_{\mathrm{all}}, \mathrm{sAUC}_{\mathrm{FS}}) - 0.65) + 1000 \cdot \max(0, 0.93 - \mathrm{sAUC}_{\mathrm{gt}}) + 1000 \cdot \max(0, 0.42 - \mathrm{minority}(z))\right] + 1000 \cdot \max(0, 55 - \mathrm{E}[N]) - \lambda_{\mathrm{size}} \mathrm{E}[N]$$

**Gradient flow.** With the reparameterization $z_i = \mathrm{clip}(\mu_i + \epsilon_i)$, the chain rule gives

$$\frac{\partial L}{\partial \mu_i} = \mathrm{E}_{\epsilon}\left[\frac{\partial L}{\partial z_i} \cdot 1\{0 < \mu_i + \epsilon_i < 1\}\right] + \left(1000 \cdot 1\{\mathrm{E}[N] < 55\} - \lambda_{\mathrm{size}}\right) \frac{\phi(\mu_i / \sigma)}{\sigma}$$

where $\partial L / \partial z_i$ goes through the linear solve for $c(z)$ and through $a_j(z)$. We use 2 Monte Carlo draws per step, Adam (learning rate 0.05), 300 steps, $\mu_i(0) = 0.5$ (all gates open) and $\mu_i \in [-3, 3]$ (the bound of the PRAE analysis). Under $\mathrm{Cost}_1$ the loss is exactly 0 once the surrogate constraints hold, so the gates stop moving. This is the size-neutral behaviour we want.

**Mask extraction with the true cost.** Every 10 steps we threshold the gates ($w_i = 1\{\mu_i > 0\}$, that is $P(z_i > 0) > 0.5$) and score the mask with the true ExtraTrees cost. At the end we also score 12 class-balanced masks "keep the top m samples by $\mu$" for m from 50 to $N_{\mathrm{pool}}$. Here $\mu$ acts as a per-sample keep score, as in the inductive mode of PRAE. STG returns the mask with the lowest true cost. In total STG uses about 43 true-cost evaluations, against 1000 for SA and 2050 for GA.

**Our opinion of the proposal.** The idea works, with one change: the gates cannot be trained on the true cost, because the ExtraTrees AUC gives no gradient. A score-function (REINFORCE) estimator on the true cost is possible, but it is very noisy with 200 to 400 gates. The surrogate route is cheap and stable, and the true-cost check at each threshold keeps the result honest: the reported numbers never come from the surrogate. The main risk is a surrogate gap (kernel ridge is not ExtraTrees, and soft ANOVA is not LinearSVC). Section 3.5 measures this gap.

### 2.3 Benchmark protocol

- **Data.** Model 1 (spiked covariance, P = 5000, |GT| = 5, local SNR = 3.0; 200 / 200 / 200 pool / test / holdout), Model 2 (Madelon, P = 2000, |GT| = 10, class_sep = 1.3, 2 clusters per class; 250 / 250 / 250) and, new in 6.0.1, Model 3 (sparse linear: $X_{ij} \sim N(0, 1)$ iid, $\beta^*_j \sim U\{-1, +1\}$ on 5 of P = 5000 features, SNR = 3.0, median split of $y^ = X\beta^ + \varepsilon$; 200 / 200 / 200). These are the Report 5 configurations. Each seed (42, 43, 44) regenerates the dataset, with the same splits as Report 5.
- **Methods.** Baseline (full pool), Random Peeling ($\tau = 50$), SA (1000 iterations), GA (50 x 40), and Sample STG. For each method mask, 20 size-matched random controls draw the same number of samples per class at random.
- **Evaluation.** Every mask is scored with the full evaluation: ExtraTrees $\mathrm{AUC}_{\mathrm{all}}$ (depth 3), oracle $\mathrm{AUC}_{\mathrm{gt}}$, and $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ for three selectors (ANOVA, ExtraTrees, LinearSVC-L1) with k = |GT|. The search sees only the test split. The holdout split is never seen.
- **Tables.** The FS column shows the selector with the highest seed-averaged $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ (Report 4 rule). **Hard** means seed-mean $\mathrm{AUC}_{\mathrm{all}} \le 0.70$, $\mathrm{AUC}_{\mathrm{AFTER\_FS}} \le 0.70$ and $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$.
- **Control test (Report 5).** The statistic is the strongest-selector $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$. The per-seed p-value is $p = (1 + \#\{r : \mathrm{AUC}^{\mathrm{ctrl}}_r \le \mathrm{AUC}^{\mathrm{opt}}\}) / 21$, and the 3 seeds are combined with Fisher's method. **Verdict:** adversarial = significant on the holdout split ($p < 0.05$); test-only = significant only on the test split; size = not different from random masks of the same size.

## 3. Synthetic Benchmark Results (Part A)

**Table 2. Model 1 (Spiked Covariance), Cost_1 (size-neutral): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200 ± 0 | 0.556 ± 0.050 | 0.889 ± 0.027 | 0.846 ± 0.093 (LinearSVC) | 0.533 ± 0.063 | 0.894 ± 0.034 | 0.854 ± 0.086 | No / No |
| Random Peeling | 127 ± 61 | 0.581 ± 0.052 | 0.872 ± 0.017 | 0.790 ± 0.034 (LinearSVC) | 0.532 ± 0.047 | 0.874 ± 0.028 | 0.792 ± 0.056 | No / No |
| Peeling Control | 127 ± 61 | 0.558 ± 0.026 | 0.881 ± 0.017 | 0.809 ± 0.060 (LinearSVC) | 0.524 ± 0.034 | 0.884 ± 0.023 | 0.816 ± 0.053 | No / No |
| SA | 148 ± 18 | 0.561 ± 0.062 | 0.898 ± 0.005 | 0.815 ± 0.057 (LinearSVC) | 0.525 ± 0.041 | 0.894 ± 0.030 | 0.836 ± 0.062 | No / No |
| SA Control | 148 ± 18 | 0.561 ± 0.010 | 0.885 ± 0.020 | 0.831 ± 0.064 (LinearSVC) | 0.545 ± 0.018 | 0.890 ± 0.032 | 0.839 ± 0.063 | No / No |
| GA | 93 ± 8 | 0.475 ± 0.038 | 0.901 ± 0.001 | 0.821 ± 0.059 (LinearSVC) | 0.532 ± 0.018 | 0.892 ± 0.037 | 0.837 ± 0.050 | No / No |
| GA Control | 93 ± 8 | 0.541 ± 0.016 | 0.876 ± 0.025 | 0.805 ± 0.078 (LinearSVC) | 0.540 ± 0.020 | 0.879 ± 0.039 | 0.810 ± 0.079 | No / No |
| Sample STG (new) | 146 ± 15 | 0.561 ± 0.051 | 0.902 ± 0.001 | 0.742 ± 0.088 (LinearSVC) | 0.549 ± 0.062 | 0.901 ± 0.027 | 0.776 ± 0.111 | No / No |
| STG Control | 146 ± 15 | 0.557 ± 0.020 | 0.883 ± 0.025 | 0.828 ± 0.078 (LinearSVC) | 0.537 ± 0.029 | 0.892 ± 0.033 | 0.836 ± 0.080 | No / No |

**Table 3. Model 1 (Spiked Covariance), Cost_2 (size reward): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200 ± 0 | 0.556 ± 0.050 | 0.889 ± 0.027 | 0.846 ± 0.093 (LinearSVC) | 0.533 ± 0.063 | 0.894 ± 0.034 | 0.854 ± 0.086 | No / No |
| Random Peeling | 127 ± 61 | 0.581 ± 0.052 | 0.872 ± 0.017 | 0.790 ± 0.034 (LinearSVC) | 0.532 ± 0.047 | 0.874 ± 0.028 | 0.792 ± 0.056 | No / No |
| Peeling Control | 127 ± 61 | 0.558 ± 0.026 | 0.881 ± 0.017 | 0.809 ± 0.060 (LinearSVC) | 0.524 ± 0.034 | 0.884 ± 0.023 | 0.816 ± 0.053 | No / No |
| SA | 164 ± 13 | 0.566 ± 0.051 | 0.896 ± 0.006 | 0.798 ± 0.102 (LinearSVC) | 0.527 ± 0.031 | 0.902 ± 0.021 | 0.820 ± 0.078 | No / No |
| SA Control | 164 ± 13 | 0.560 ± 0.020 | 0.887 ± 0.022 | 0.836 ± 0.073 (LinearSVC) | 0.550 ± 0.024 | 0.891 ± 0.035 | 0.841 ± 0.075 | No / No |
| GA | 133 ± 7 | 0.520 ± 0.010 | 0.905 ± 0.004 | 0.816 ± 0.098 (LinearSVC) | 0.486 ± 0.009 | 0.897 ± 0.024 | 0.814 ± 0.124 | No / No |
| GA Control | 133 ± 7 | 0.565 ± 0.019 | 0.883 ± 0.024 | 0.825 ± 0.079 (LinearSVC) | 0.539 ± 0.023 | 0.890 ± 0.034 | 0.833 ± 0.074 | No / No |
| Sample STG (new) | 162 ± 3 | 0.536 ± 0.032 | 0.901 ± 0.004 | 0.786 ± 0.119 (LinearSVC) | 0.553 ± 0.050 | 0.903 ± 0.025 | 0.829 ± 0.121 | No / No |
| STG Control | 162 ± 3 | 0.560 ± 0.015 | 0.885 ± 0.022 | 0.838 ± 0.076 (LinearSVC) | 0.542 ± 0.031 | 0.890 ± 0.037 | 0.841 ± 0.085 | No / No |

**Table 4. Model 2 (Madelon), Cost_1 (size-neutral): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 250 ± 0 | 0.678 ± 0.043 | 0.971 ± 0.008 | 0.940 ± 0.035 (ANOVA) | 0.690 ± 0.041 | 0.978 ± 0.005 | 0.940 ± 0.032 | No / No |
| Random Peeling | 58 ± 14 | 0.589 ± 0.049 | 0.934 ± 0.003 | 0.760 ± 0.046 (LinearSVC) | 0.562 ± 0.018 | 0.953 ± 0.016 | 0.794 ± 0.017 | No / No |
| Peeling Control | 58 ± 14 | 0.573 ± 0.034 | 0.944 ± 0.013 | 0.774 ± 0.045 (LinearSVC) | 0.580 ± 0.023 | 0.953 ± 0.013 | 0.793 ± 0.048 | No / No |
| SA | 212 ± 7 | 0.698 ± 0.101 | 0.967 ± 0.012 | 0.903 ± 0.075 (ExtraTrees) | 0.689 ± 0.081 | 0.976 ± 0.006 | 0.924 ± 0.058 | No / No |
| SA Control | 212 ± 7 | 0.675 ± 0.065 | 0.970 ± 0.013 | 0.923 ± 0.047 (ANOVA) | 0.681 ± 0.071 | 0.975 ± 0.006 | 0.928 ± 0.041 | No / No |
| GA | 111 ± 18 | 0.640 ± 0.018 | 0.962 ± 0.016 | 0.809 ± 0.075 (LinearSVC) | 0.640 ± 0.043 | 0.967 ± 0.009 | 0.831 ± 0.038 | No / No |
| GA Control | 111 ± 18 | 0.627 ± 0.060 | 0.959 ± 0.012 | 0.846 ± 0.038 (LinearSVC) | 0.636 ± 0.050 | 0.966 ± 0.009 | 0.856 ± 0.046 | No / No |
| Sample STG (new) | 171 ± 32 | 0.619 ± 0.058 | 0.971 ± 0.011 | 0.717 ± 0.031 (ExtraTrees) | 0.613 ± 0.038 | 0.974 ± 0.015 | 0.784 ± 0.027 | No / No |
| STG Control | 171 ± 32 | 0.654 ± 0.042 | 0.967 ± 0.010 | 0.894 ± 0.039 (ANOVA) | 0.668 ± 0.051 | 0.973 ± 0.008 | 0.909 ± 0.038 | No / No |

**Table 5. Model 2 (Madelon), Cost_2 (size reward): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 250 ± 0 | 0.678 ± 0.043 | 0.971 ± 0.008 | 0.940 ± 0.035 (ANOVA) | 0.690 ± 0.041 | 0.978 ± 0.005 | 0.940 ± 0.032 | No / No |
| Random Peeling | 58 ± 14 | 0.589 ± 0.049 | 0.934 ± 0.003 | 0.760 ± 0.046 (LinearSVC) | 0.562 ± 0.018 | 0.953 ± 0.016 | 0.794 ± 0.017 | No / No |
| Peeling Control | 58 ± 14 | 0.573 ± 0.034 | 0.944 ± 0.013 | 0.774 ± 0.045 (LinearSVC) | 0.580 ± 0.023 | 0.953 ± 0.013 | 0.793 ± 0.048 | No / No |
| SA | 219 ± 14 | 0.673 ± 0.065 | 0.965 ± 0.015 | 0.907 ± 0.057 (ExtraTrees) | 0.675 ± 0.070 | 0.977 ± 0.008 | 0.922 ± 0.037 | No / No |
| SA Control | 219 ± 14 | 0.677 ± 0.066 | 0.969 ± 0.014 | 0.924 ± 0.048 (ANOVA) | 0.688 ± 0.066 | 0.976 ± 0.006 | 0.931 ± 0.039 | No / No |
| GA | 156 ± 29 | 0.592 ± 0.028 | 0.972 ± 0.014 | 0.806 ± 0.014 (ExtraTrees) | 0.595 ± 0.065 | 0.977 ± 0.008 | 0.851 ± 0.030 | No / No |
| GA Control | 156 ± 29 | 0.646 ± 0.055 | 0.964 ± 0.010 | 0.887 ± 0.043 (ANOVA) | 0.646 ± 0.054 | 0.971 ± 0.010 | 0.899 ± 0.042 | No / No |
| Sample STG (new) | 190 ± 29 | 0.616 ± 0.023 | 0.968 ± 0.021 | 0.798 ± 0.039 (LinearSVC) | 0.662 ± 0.044 | 0.976 ± 0.006 | 0.822 ± 0.041 | No / No |
| STG Control | 190 ± 29 | 0.671 ± 0.049 | 0.969 ± 0.011 | 0.917 ± 0.035 (ANOVA) | 0.682 ± 0.063 | 0.974 ± 0.007 | 0.921 ± 0.040 | No / No |

**Table 6. Model 3 (Sparse Linear), Cost_1 (size-neutral): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200 ± 0 | 0.600 ± 0.063 | 0.935 ± 0.007 | 0.935 ± 0.007 (LinearSVC) | 0.588 ± 0.055 | 0.928 ± 0.006 | 0.928 ± 0.006 | No / No |
| Random Peeling | 160 ± 20 | 0.568 ± 0.043 | 0.927 ± 0.007 | 0.927 ± 0.007 (LinearSVC) | 0.587 ± 0.073 | 0.915 ± 0.009 | 0.915 ± 0.009 | No / No |
| Peeling Control | 160 ± 20 | 0.568 ± 0.019 | 0.928 ± 0.009 | 0.906 ± 0.031 (LinearSVC) | 0.573 ± 0.024 | 0.920 ± 0.007 | 0.900 ± 0.026 | No / No |
| SA | 155 ± 13 | 0.571 ± 0.060 | 0.916 ± 0.018 | 0.841 ± 0.056 (LinearSVC) | 0.571 ± 0.026 | 0.914 ± 0.014 | 0.862 ± 0.042 | No / No |
| SA Control | 155 ± 13 | 0.567 ± 0.031 | 0.928 ± 0.004 | 0.921 ± 0.011 (LinearSVC) | 0.575 ± 0.030 | 0.919 ± 0.005 | 0.910 ± 0.004 | No / No |
| GA | 106 ± 8 | 0.596 ± 0.008 | 0.920 ± 0.010 | 0.776 ± 0.018 (LinearSVC) | 0.496 ± 0.033 | 0.907 ± 0.009 | 0.757 ± 0.026 | No / No |
| GA Control | 106 ± 8 | 0.548 ± 0.023 | 0.917 ± 0.003 | 0.778 ± 0.064 (LinearSVC) | 0.559 ± 0.015 | 0.909 ± 0.008 | 0.777 ± 0.057 | No / No |
| Sample STG (new) | 160 ± 5 | 0.533 ± 0.022 | 0.903 ± 0.002 | 0.727 ± 0.172 (LinearSVC) | 0.502 ± 0.011 | 0.900 ± 0.015 | 0.742 ± 0.173 | No / No |
| STG Control | 160 ± 5 | 0.573 ± 0.016 | 0.928 ± 0.005 | 0.920 ± 0.011 (LinearSVC) | 0.570 ± 0.021 | 0.921 ± 0.008 | 0.914 ± 0.007 | No / No |

**Table 7. Model 3 (Sparse Linear), Cost_2 (size reward): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200 ± 0 | 0.600 ± 0.063 | 0.935 ± 0.007 | 0.935 ± 0.007 (LinearSVC) | 0.588 ± 0.055 | 0.928 ± 0.006 | 0.928 ± 0.006 | No / No |
| Random Peeling | 160 ± 20 | 0.568 ± 0.043 | 0.927 ± 0.007 | 0.927 ± 0.007 (LinearSVC) | 0.587 ± 0.073 | 0.915 ± 0.009 | 0.915 ± 0.009 | No / No |
| Peeling Control | 160 ± 20 | 0.568 ± 0.019 | 0.928 ± 0.009 | 0.906 ± 0.031 (LinearSVC) | 0.573 ± 0.024 | 0.920 ± 0.007 | 0.900 ± 0.026 | No / No |
| SA | 177 ± 10 | 0.538 ± 0.091 | 0.921 ± 0.015 | 0.921 ± 0.015 (LinearSVC) | 0.551 ± 0.050 | 0.923 ± 0.010 | 0.923 ± 0.010 | No / No |
| SA Control | 177 ± 10 | 0.585 ± 0.019 | 0.929 ± 0.006 | 0.926 ± 0.005 (LinearSVC) | 0.575 ± 0.017 | 0.921 ± 0.007 | 0.919 ± 0.008 | No / No |
| GA | 153 ± 6 | 0.564 ± 0.069 | 0.926 ± 0.012 | 0.902 ± 0.053 (LinearSVC) | 0.608 ± 0.030 | 0.909 ± 0.014 | 0.880 ± 0.063 | No / No |
| GA Control | 153 ± 6 | 0.574 ± 0.025 | 0.928 ± 0.006 | 0.915 ± 0.007 (LinearSVC) | 0.576 ± 0.016 | 0.919 ± 0.005 | 0.907 ± 0.011 | No / No |
| Sample STG (new) | 172 ± 5 | 0.555 ± 0.029 | 0.923 ± 0.005 | 0.847 ± 0.066 (LinearSVC) | 0.567 ± 0.019 | 0.905 ± 0.007 | 0.853 ± 0.052 | No / No |
| STG Control | 172 ± 5 | 0.579 ± 0.034 | 0.931 ± 0.003 | 0.929 ± 0.003 (LinearSVC) | 0.580 ± 0.027 | 0.921 ± 0.005 | 0.919 ± 0.004 | No / No |

Baselines: Model 1 has $\mathrm{AUC}_{\mathrm{gt}}$ = 0.889 at full N, just below the 0.90 floor (as in Reports 4 and 5). Model 2 is easy for FS (0.940). Model 3 is the easiest for FS (0.935, LinearSVC) and has the weakest full-feature classifier ($\mathrm{AUC}_{\mathrm{all}}$ = 0.600). The full per-method tables for the legacy cost are in Appendix C.

![Figure 1. Part A on the unseen holdout split, all tracks (rows) and costs (columns). Solid bars: method mask; hatched bars: mean of 20 random masks with the same N and class balance. Green line: Baseline. N under each pair: kept samples.](../output/phase_6_0_1/report_plots/partA_holdout_controls.png)

### 3.1 Size-matched controls and verdicts

**Table 8. Model 1 (Spiked Covariance): method vs. its size-matched random control (strongest-selector AUC_AFTER_FS). Fisher p combines the 3 per-seed empirical p-values (minimum possible 0.006).**

| Cost | Method | AUC_FS opt / ctrl (holdout) | Delta (holdout) | Fisher p test | Fisher p holdout | Selection share (holdout) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Legacy cost (+N) | Peeling | 0.807 / 0.823 | -0.016 | 0.293 | 0.262 | 34% | size |
| Legacy cost (+N) | SA | 0.785 / 0.765 | +0.020 | 0.221 | 0.298 | none | size |
| Legacy cost (+N) | GA | 0.727 / 0.741 | -0.014 | 0.287 | 0.218 | 11% | size |
| Legacy cost (+N) | STG | 0.646 / 0.752 | -0.106 | 0.010 | 0.023 | 51% | adversarial |
| Cost_1 (size-neutral) | Peeling | 0.807 / 0.823 | -0.016 | 0.293 | 0.262 | 34% | size |
| Cost_1 (size-neutral) | SA | 0.843 / 0.849 | -0.006 | 0.472 | 0.475 | 55% | size |
| Cost_1 (size-neutral) | GA | 0.837 / 0.815 | +0.023 | 0.779 | 0.855 | none | size |
| Cost_1 (size-neutral) | STG | 0.813 / 0.851 | -0.038 | 0.013 | 0.010 | 94% | adversarial |
| Cost_2 (size reward) | Peeling | 0.807 / 0.823 | -0.016 | 0.293 | 0.262 | 34% | size |
| Cost_2 (size reward) | SA | 0.848 / 0.852 | -0.004 | 0.346 | 0.239 | 78% | size |
| Cost_2 (size reward) | GA | 0.853 / 0.842 | +0.011 | 0.618 | 0.651 | none | size |
| Cost_2 (size reward) | STG | 0.831 / 0.850 | -0.019 | 0.017 | 0.205 | 83% | test-only |

**Table 9. Model 2 (Madelon): method vs. its size-matched random control (strongest-selector AUC_AFTER_FS). Fisher p combines the 3 per-seed empirical p-values (minimum possible 0.006).**

| Cost | Method | AUC_FS opt / ctrl (holdout) | Delta (holdout) | Fisher p test | Fisher p holdout | Selection share (holdout) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Legacy cost (+N) | Peeling | 0.816 / 0.806 | +0.011 | 0.413 | 0.696 | none | size |
| Legacy cost (+N) | SA | 0.836 / 0.865 | -0.029 | 0.147 | 0.113 | 27% | size |
| Legacy cost (+N) | GA | 0.702 / 0.798 | -0.096 | 0.036 | 0.056 | 40% | test-only |
| Legacy cost (+N) | STG | 0.569 / 0.800 | -0.232 | 0.006 | 0.006 | 62% | adversarial |
| Cost_1 (size-neutral) | Peeling | 0.816 / 0.806 | +0.011 | 0.413 | 0.696 | none | size |
| Cost_1 (size-neutral) | SA | 0.924 / 0.933 | -0.009 | 0.064 | 0.324 | 48% | size |
| Cost_1 (size-neutral) | GA | 0.831 / 0.876 | -0.045 | 0.127 | 0.089 | 41% | size |
| Cost_1 (size-neutral) | STG | 0.784 / 0.921 | -0.136 | 0.006 | 0.006 | 86% | adversarial |
| Cost_2 (size reward) | Peeling | 0.816 / 0.806 | +0.011 | 0.413 | 0.696 | none | size |
| Cost_2 (size reward) | SA | 0.927 / 0.936 | -0.009 | 0.041 | 0.104 | 55% | test-only |
| Cost_2 (size reward) | GA | 0.862 / 0.910 | -0.048 | 0.020 | 0.039 | 59% | adversarial |
| Cost_2 (size reward) | STG | 0.827 / 0.927 | -0.100 | 0.006 | 0.006 | 87% | adversarial |

**Table 10. Model 3 (Sparse Linear): method vs. its size-matched random control (strongest-selector AUC_AFTER_FS). Fisher p combines the 3 per-seed empirical p-values (minimum possible 0.006).**

| Cost | Method | AUC_FS opt / ctrl (holdout) | Delta (holdout) | Fisher p test | Fisher p holdout | Selection share (holdout) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Legacy cost (+N) | Peeling | 0.915 / 0.901 | +0.014 | 0.768 | 0.577 | none | size |
| Legacy cost (+N) | SA | 0.552 / 0.577 | -0.024 | 0.395 | 0.508 | 6% | size |
| Legacy cost (+N) | GA | 0.545 / 0.599 | -0.053 | 0.215 | 0.147 | 14% | size |
| Legacy cost (+N) | STG | 0.561 / 0.646 | -0.086 | 0.006 | 0.039 | 23% | adversarial |
| Cost_1 (size-neutral) | Peeling | 0.915 / 0.901 | +0.014 | 0.768 | 0.577 | none | size |
| Cost_1 (size-neutral) | SA | 0.862 / 0.912 | -0.050 | 0.020 | 0.048 | 75% | adversarial |
| Cost_1 (size-neutral) | GA | 0.757 / 0.792 | -0.036 | 0.570 | 0.326 | 21% | size |
| Cost_1 (size-neutral) | STG | 0.762 / 0.915 | -0.153 | 0.020 | 0.026 | 92% | adversarial |
| Cost_2 (size reward) | Peeling | 0.915 / 0.901 | +0.014 | 0.768 | 0.577 | none | size |
| Cost_2 (size reward) | SA | 0.923 / 0.919 | +0.004 | 0.104 | 0.472 | none | size |
| Cost_2 (size reward) | GA | 0.880 / 0.909 | -0.030 | 0.316 | 0.221 | 61% | size |
| Cost_2 (size reward) | STG | 0.853 / 0.920 | -0.067 | 0.020 | 0.017 | 89% | adversarial |

**STG is adversarial in 8 of 9 cases** and test-only in the remaining one (Model 1, $\mathrm{Cost}_2$). On Madelon its holdout Fisher p is the smallest possible value (0.006) under all three costs: in every seed, the STG mask is harder than all 20 random masks. **SA** is adversarial only on Model 3 with $\mathrm{Cost}_1$. **GA** is adversarial on Madelon with $\mathrm{Cost}_2$; with the legacy cost it is borderline (test p = 0.036, holdout p = 0.056). Report 5 gave holdout p = 0.036 for the same GA masks; the difference comes only from a different random draw of the 20 controls (Phase 6 draws the Peeling controls first from the same random stream), so this verdict is not stable. **Random Peeling** is never different from its control, as expected.

### 3.2 Sample-size collapse under the three costs

![Figure 2. Kept samples N per optimizer and cost function (mean ± std, 3 seeds).](../output/phase_6_0_1/report_plots/cost_vs_n.png)

With the legacy cost, GA goes to the N = 50 floor on all three models, and STG does the same (54 / 50 / 69): its loss rewards every closed gate. SA reaches the floor only in the seeds where it finds a feasible mask. With $\mathrm{Cost}_1$ GA keeps 93 / 111 / 106 (Models 1 / 2 / 3), with $\mathrm{Cost}_2$ 133 / 156 / 153. GA still removes about half of the pool under $\mathrm{Cost}_1$, because its random initial population keeps about 50% of the samples, and nothing pushes it back up. STG starts with all gates open and stops as soon as the surrogate constraints hold, so under $\mathrm{Cost}_1$ it keeps 146 / 171 / 160. SA keeps even more, but mostly because it often never reaches feasibility and stays near the full pool.

### 3.3 Optimizer budget

**Table 11. True-cost evaluations, runtime per seed (one process; the machine was shared by 30 to 60 jobs, so times are only comparable within a run), and seeds where the best mask is feasible in the search loop.**

| Track | Cost | Method | True-cost evaluations | Runtime per seed (s) | In-loop feasible seeds |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | Cost_1 (size-neutral) | SA | 1000 | 918 | 2 / 3 |
| Model 1 (Spiked Covariance) | Cost_1 (size-neutral) | GA | 2050 | 930 | 3 / 3 |
| Model 1 (Spiked Covariance) | Cost_1 (size-neutral) | Sample STG (new) | 43 | 75 | 3 / 3 |
| Model 1 (Spiked Covariance) | Cost_2 (size reward) | SA | 1000 | 904 | 1 / 3 |
| Model 1 (Spiked Covariance) | Cost_2 (size reward) | GA | 2050 | 936 | 3 / 3 |
| Model 1 (Spiked Covariance) | Cost_2 (size reward) | Sample STG (new) | 43 | 80 | 2 / 3 |
| Model 1 (Spiked Covariance) | Legacy cost (+N) | SA | 1000 | 439 | 2 / 3 |
| Model 1 (Spiked Covariance) | Legacy cost (+N) | GA | 2050 | 811 | 3 / 3 |
| Model 1 (Spiked Covariance) | Legacy cost (+N) | Sample STG (new) | 43 | 94 | 2 / 3 |
| Model 2 (Madelon) | Cost_1 (size-neutral) | SA | 1000 | 898 | 1 / 3 |
| Model 2 (Madelon) | Cost_1 (size-neutral) | GA | 2050 | 928 | 3 / 3 |
| Model 2 (Madelon) | Cost_1 (size-neutral) | Sample STG (new) | 43 | 43 | 3 / 3 |
| Model 2 (Madelon) | Cost_2 (size reward) | SA | 1000 | 901 | 0 / 3 |
| Model 2 (Madelon) | Cost_2 (size reward) | GA | 2050 | 940 | 3 / 3 |
| Model 2 (Madelon) | Cost_2 (size reward) | Sample STG (new) | 43 | 54 | 3 / 3 |
| Model 2 (Madelon) | Legacy cost (+N) | SA | 1000 | 425 | 1 / 3 |
| Model 2 (Madelon) | Legacy cost (+N) | GA | 2050 | 792 | 3 / 3 |
| Model 2 (Madelon) | Legacy cost (+N) | Sample STG (new) | 43 | 49 | 3 / 3 |
| Model 3 (Sparse Linear) | Cost_1 (size-neutral) | SA | 1000 | 444 | 3 / 3 |
| Model 3 (Sparse Linear) | Cost_1 (size-neutral) | GA | 2050 | 815 | 3 / 3 |
| Model 3 (Sparse Linear) | Cost_1 (size-neutral) | Sample STG (new) | 43 | 87 | 3 / 3 |
| Model 3 (Sparse Linear) | Cost_2 (size reward) | SA | 1000 | 435 | 2 / 3 |
| Model 3 (Sparse Linear) | Cost_2 (size reward) | GA | 2050 | 827 | 3 / 3 |
| Model 3 (Sparse Linear) | Cost_2 (size reward) | Sample STG (new) | 43 | 95 | 2 / 3 |
| Model 3 (Sparse Linear) | Legacy cost (+N) | SA | 1000 | 438 | 3 / 3 |
| Model 3 (Sparse Linear) | Legacy cost (+N) | GA | 2050 | 807 | 3 / 3 |
| Model 3 (Sparse Linear) | Legacy cost (+N) | Sample STG (new) | 43 | 94 | 1 / 3 |

STG needs about 48 times fewer true-cost evaluations than GA and is 8 to 20 times faster in wall-clock time. In-loop feasibility uses the fast ANOVA check, not the full 3-selector evaluation of the tables.

### 3.4 How STG trains

![Figure 3. Sample STG on Madelon (Cost_1, seed 42). Left: surrogate soft AUC (dashed) and true ExtraTrees AUC of the thresholded mask (dots). Right: expected and actual number of open gates.](../output/phase_6_0_1/report_plots/stg_training_curve.png)

The surrogate follows the direction of the true AUCs: in the first 50 steps the true $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ falls from 0.96 to 0.70 and the surrogate from 0.89 to 0.62, while $\mathrm{AUC}_{\mathrm{gt}}$ stays near 0.97. The surrogate is about 0.08 lower than the trees; the 0.05 safety margin in the loss absorbs most of this offset. The gates close until the constraints are met, then the loss is 0 and the mask stops changing at about 150 samples. Under $\mathrm{Cost}_1$ nothing pushes further down, which is the intended size-neutral behaviour. Under the legacy cost the size term keeps closing gates until the N = 55 target of the loss, and the rank sweep then picks a mask near N = 50.

### 3.5 Why no size-neutral mask is fully Hard: the in-loop proxy gap

The in-loop cost estimates $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ with ANOVA only (as in Reports 4 and 5). With the legacy cost, the extra pressure towards N = 50 makes the mask so small that all selectors fail. Without it, the optimizers find the cheapest masks that fool ANOVA, and the other selectors still work: on Madelon STG gives ANOVA-feasible masks in every seed, but the winner selector reaches 0.717 on test. On Models 1 and 3, LinearSVC is the winner selector for almost every method, and it stays at 0.74 to 0.92 on holdout. The fix is direct: use the maximum over the three selectors inside the loop (STG can use a soft L1-linear surrogate in addition to soft ANOVA).

### 3.6 Complete cost-function comparison

**Table 12. All methods under the three costs, holdout split (seed means; Hard column: test / holdout; verdict from Section 3.1). Random Peeling does not use the cost and is listed once per cost only for completeness.**

| Track | Method | Cost | N | AUC_all | AUC_AFTER_FS | AUC_gt | Hard test / holdout | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | SA | Legacy cost (+N) | 81 ± 54 | 0.536 | 0.784 (LinearSVC) | 0.878 | No / No | size |
| Model 1 (Spiked Covariance) | SA | Cost_1 (size-neutral) | 148 ± 18 | 0.525 | 0.836 (LinearSVC) | 0.894 | No / No | size |
| Model 1 (Spiked Covariance) | SA | Cost_2 (size reward) | 164 ± 13 | 0.527 | 0.820 (LinearSVC) | 0.902 | No / No | size |
| Model 1 (Spiked Covariance) | GA | Legacy cost (+N) | 50 ± 0 | 0.513 | 0.727 (LinearSVC) | 0.884 | Yes / No | size |
| Model 1 (Spiked Covariance) | GA | Cost_1 (size-neutral) | 93 ± 8 | 0.532 | 0.837 (LinearSVC) | 0.892 | No / No | size |
| Model 1 (Spiked Covariance) | GA | Cost_2 (size reward) | 133 ± 7 | 0.486 | 0.814 (LinearSVC) | 0.897 | No / No | size |
| Model 1 (Spiked Covariance) | Sample STG (new) | Legacy cost (+N) | 54 ± 7 | 0.519 | 0.646 (LinearSVC) | 0.880 | Yes / No | adversarial |
| Model 1 (Spiked Covariance) | Sample STG (new) | Cost_1 (size-neutral) | 146 ± 15 | 0.549 | 0.776 (LinearSVC) | 0.901 | No / No | adversarial |
| Model 1 (Spiked Covariance) | Sample STG (new) | Cost_2 (size reward) | 162 ± 3 | 0.553 | 0.829 (LinearSVC) | 0.903 | No / No | test-only |
| Model 2 (Madelon) | SA | Legacy cost (+N) | 118 ± 60 | 0.632 | 0.834 (LinearSVC) | 0.962 | No / No | size |
| Model 2 (Madelon) | SA | Cost_1 (size-neutral) | 212 ± 7 | 0.689 | 0.924 (ExtraTrees) | 0.976 | No / No | size |
| Model 2 (Madelon) | SA | Cost_2 (size reward) | 219 ± 14 | 0.675 | 0.922 (ExtraTrees) | 0.977 | No / No | test-only |
| Model 2 (Madelon) | GA | Legacy cost (+N) | 55 ± 8 | 0.555 | 0.702 (LinearSVC) | 0.943 | Yes / No | test-only |
| Model 2 (Madelon) | GA | Cost_1 (size-neutral) | 111 ± 18 | 0.640 | 0.831 (LinearSVC) | 0.967 | No / No | size |
| Model 2 (Madelon) | GA | Cost_2 (size reward) | 156 ± 29 | 0.595 | 0.851 (ExtraTrees) | 0.977 | No / No | adversarial |
| Model 2 (Madelon) | Sample STG (new) | Legacy cost (+N) | 50 ± 0 | 0.567 | 0.562 (ExtraTrees) | 0.950 | Yes / Yes | adversarial |
| Model 2 (Madelon) | Sample STG (new) | Cost_1 (size-neutral) | 171 ± 32 | 0.613 | 0.784 (ExtraTrees) | 0.974 | No / No | adversarial |
| Model 2 (Madelon) | Sample STG (new) | Cost_2 (size reward) | 190 ± 29 | 0.662 | 0.822 (LinearSVC) | 0.976 | No / No | adversarial |
| Model 3 (Sparse Linear) | SA | Legacy cost (+N) | 50 ± 0 | 0.527 | 0.534 (LinearSVC) | 0.889 | Yes / No | size |
| Model 3 (Sparse Linear) | SA | Cost_1 (size-neutral) | 155 ± 13 | 0.571 | 0.862 (LinearSVC) | 0.914 | No / No | adversarial |
| Model 3 (Sparse Linear) | SA | Cost_2 (size reward) | 177 ± 10 | 0.551 | 0.923 (LinearSVC) | 0.923 | No / No | size |
| Model 3 (Sparse Linear) | GA | Legacy cost (+N) | 50 ± 0 | 0.508 | 0.527 (ANOVA) | 0.879 | Yes / No | size |
| Model 3 (Sparse Linear) | GA | Cost_1 (size-neutral) | 106 ± 8 | 0.496 | 0.757 (LinearSVC) | 0.907 | No / No | size |
| Model 3 (Sparse Linear) | GA | Cost_2 (size reward) | 153 ± 6 | 0.608 | 0.880 (LinearSVC) | 0.909 | No / No | size |
| Model 3 (Sparse Linear) | Sample STG (new) | Legacy cost (+N) | 69 ± 22 | 0.530 | 0.534 (LinearSVC) | 0.861 | No / No | adversarial |
| Model 3 (Sparse Linear) | Sample STG (new) | Cost_1 (size-neutral) | 160 ± 5 | 0.502 | 0.742 (LinearSVC) | 0.900 | No / No | adversarial |
| Model 3 (Sparse Linear) | Sample STG (new) | Cost_2 (size reward) | 172 ± 5 | 0.567 | 0.853 (LinearSVC) | 0.905 | No / No | adversarial |

**Reading the comparison.** (1) **Hard on holdout (seed means):** only Sample STG (new) / Model 2 (Madelon) / Legacy cost (+N). (2) **The legacy cost works through two effects at once.** At N = 50 the random control masks are already much harder than the Baseline (for example Madelon: Baseline 0.943, random 50-sample masks 0.800), and STG adds a large selection effect on top (0.569). For SA and GA the selection effect is small and not significant on Models 1 and 3. (3) **The size-neutral costs isolate the selection effect.** STG's selection share of the holdout drop is 83 to 94% under $\mathrm{Cost}_1$ / $\mathrm{Cost}_2$ on all models, but the absolute drop is smaller, and the GT oracle stays higher (0.90 to 0.98, against 0.86 to 0.95 with the legacy cost). (4) **Size reward vs. size-neutral** ($\mathrm{Cost}_2$ vs. $\mathrm{Cost}_1$): the size reward keeps 10 to 50 more samples and weakens STG a little (higher $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ in all three models), but it makes GA adversarial on Madelon. **Which cost to use** depends on the goal: for a benchmark that must be Hard now, the legacy cost with STG; for a benchmark where the hardness must come from the choice of samples and not from their number, $\mathrm{Cost}_1$ with a stronger in-loop FS check.

### 3.7 Model 3 (sparse linear, signed beta)

Model 3 has independent Gaussian features, so the 5 active features are the only signal and each one has a clear marginal effect. The Baseline is easy for FS (0.928 on holdout with LinearSVC, recall 1.0) and the GT oracle is strong (0.928). **Legacy cost:** SA and GA reach N = 50 and are Hard on test, but not on holdout ($\mathrm{AUC}_{\mathrm{gt}}$ falls to 0.88 to 0.89) and not different from random 50-sample masks: at N = 50 the 5000-dimensional linear problem is already in the hard regime for FS (Report 5, Section 5.3). STG at N = 69 is adversarial (p = 0.039) but loses the GT oracle on holdout (0.861). **Size-neutral cost** ($\mathrm{Cost}_1$): STG lowers holdout $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ to 0.742 at N = 160, with $\mathrm{AUC}_{\mathrm{gt}}$ = 0.900, exactly at the 0.90 floor. The seed spread is large: the strongest-selector values per seed are 0.63, 0.74 and 0.92 (seed 44 is not hardened at all). SA becomes adversarial here for the first time (0.862 vs. 0.912, p = 0.048), but at N = 155 its effect is small. The signed coefficients do not change this picture: with independent features the sign of $\beta^*_j$ does not change the marginal signal of feature j (Report 5, Section 4.6).

## 4. Madelon Phase Transition and Sensitivity Analysis (Part B)

This part is unchanged from Report 6.0.0 ($\mathrm{Cost}_1$ only).

**Protocol.** Each cell and seed regenerates Madelon (pool / test / holdout = 250 / 250 / 250, P = 2000, flip_y = 0.01, 2 clusters per class, no redundant features unless varied; GT = informative features, k = n_informative). We run the Baseline, Sample STG (200 steps) and a short GA (20 x 10), all with $\mathrm{Cost}_1$. A cell-seed is a **success** if one of the two masks is Hard with the strongest selector (stricter than the winner rule). Regimes: **W** = GT oracle below 0.90 at full N (the generator itself is too hard); **T** = already Hard at full N; **A** = adversarial window (success in at least 2 of 3 seeds on test); **R** = resistant.

![Figure 4. Madelon phase diagram, mean of 3 seeds. Top: Baseline FS recovery and GT oracle. Bottom left: best hardened AUC_AFTER_FS on holdout; bottom right: success rate on test, with the regime letter.](../output/phase_6_0_1/report_plots/madelon_phase_diagram.png)

**Table 13. Core grid: regime (success rate test / holdout), 3 seeds per cell.**

| n_informative | sep 0.8 | sep 1.0 | sep 1.2 | sep 1.4 | sep 1.6 | sep 1.8 | sep 2.0 | sep 2.2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 5 | A (67% / 67%) | R (33% / 33%) | R (0% / 0%) | A (67% / 33%) | A (67% / 33%) | A (67% / 67%) | R (0% / 0%) | A (67% / 67%) |
| 10 | A (100% / 67%) | A (67% / 33%) | R (33% / 0%) | R (33% / 0%) | A (67% / 33%) | R (33% / 33%) | R (0% / 33%) | R (0% / 0%) |
| 15 | A (67% / 33%) | R (33% / 0%) | A (67% / 0%) | R (33% / 0%) | A (67% / 67%) | R (33% / 0%) | R (33% / 0%) | R (0% / 0%) |
| 20 | T (100% / 67%) | A (100% / 67%) | R (33% / 0%) | R (33% / 0%) | R (33% / 0%) | R (0% / 0%) | R (33% / 0%) | R (33% / 33%) |

**Reading the diagram.** (1) **FS recovery grows with class_sep.** The Baseline strongest-selector $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ goes from 0.68 to 0.88 at class_sep = 0.8 to 0.94 to 0.99 at class_sep >= 1.6. More informative features make FS recovery harder at low separation (0.88 for 5 features, 0.68 for 20 features at class_sep = 0.8): the signal per feature is weaker and is spread over more dimensions. (2) **Super-features.** From class_sep = 1.4, the depth-3 tree on all 2000 features already reaches $\mathrm{AUC}_{\mathrm{all}} \ge 0.70$ (mean over n_informative). Then the optimizer must break $\mathrm{AUC}_{\mathrm{all}}$ as well as FS, and the success rate drops: 71% (test) / 46% (holdout) for class_sep <= 1.0, against 35% / 20% for class_sep >= 1.4. (3) **The sweet spot** for adversarial selection is class_sep in [0.8, 1.0] with 10 to 20 informative features: the Baseline is easy for FS (0.75 to 0.87) and the GT oracle is strong (0.92 to 0.96), but no single feature dominates. (4) **STG is the stronger optimizer at this budget**: STG succeeds in 38% of all cell-seeds, the short GA (20 x 10, 230 evaluations) in 14%. Holdout success is always lower than test success, because the search fits the test split (Report 5).

![Figure 5. One-factor sweeps at n_informative = 10. Dashed: Baseline AUC_AFTER_FS (test). Solid: best hardened mask on holdout. Dotted red: 0.70.](../output/phase_6_0_1/report_plots/madelon_secondary_sweeps.png)

**Table 14. One-factor sweeps (n_informative = 10). Baseline strongest AUC_AFTER_FS / AUC_gt, and regime with success rate (test / holdout).**

| Factor | Level | sep 1.0: base FS / gt | sep 1.0: success test / holdout | sep 1.4: base FS / gt | sep 1.4: success test / holdout | sep 1.8: base FS / gt | sep 1.8: success test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| n_redundant | 0.0 | 0.87 / 0.95 | A 67% / 33% | 0.95 / 0.98 | R 33% / 0% | 0.98 / 0.99 | R 33% / 33% |
| n_redundant | 5.0 | 0.92 / 0.95 | A 67% / 33% | 0.97 / 0.98 | R 33% / 0% | 0.98 / 0.99 | A 67% / 33% |
| n_redundant | 10.0 | 0.91 / 0.96 | R 33% / 33% | 0.97 / 0.98 | A 67% / 33% | 0.99 / 0.99 | A 100% / 33% |
| n_redundant | 20.0 | 0.93 / 0.95 | A 67% / 0% | 0.97 / 0.98 | A 67% / 33% | 0.99 / 0.99 | R 0% / 0% |
| n_clusters_per_class | 1.0 | 0.96 / 0.99 | R 33% / 0% | 0.98 / 0.99 | A 67% / 33% | 0.99 / 1.00 | R 33% / 0% |
| n_clusters_per_class | 2.0 | 0.87 / 0.95 | A 67% / 33% | 0.95 / 0.98 | R 33% / 0% | 0.98 / 0.99 | R 33% / 33% |
| n_clusters_per_class | 4.0 | 0.70 / 0.87 | W 67% / 0% | 0.82 / 0.94 | R 33% / 67% | 0.90 / 0.98 | R 33% / 33% |
| n_clusters_per_class | 8.0 | 0.60 / 0.79 | W 0% / 0% | 0.64 / 0.87 | W 100% / 33% | 0.70 / 0.93 | T 100% / 67% |
| flip_y | 0.0 | 0.86 / 0.94 | R 33% / 0% | 0.95 / 0.98 | A 67% / 0% | 0.98 / 1.00 | R 33% / 33% |
| flip_y | 0.01 | 0.87 / 0.95 | A 67% / 33% | 0.95 / 0.98 | R 33% / 0% | 0.98 / 0.99 | R 33% / 33% |
| flip_y | 0.05 | 0.85 / 0.94 | A 100% / 33% | 0.93 / 0.96 | A 67% / 0% | 0.96 / 0.98 | R 33% / 33% |
| flip_y | 0.1 | 0.83 / 0.93 | A 100% / 33% | 0.92 / 0.96 | A 100% / 0% | 0.95 / 0.96 | A 100% / 67% |
| n_features | 500.0 | 0.89 / 0.94 | R 33% / 0% | 0.95 / 0.98 | A 67% / 0% | 0.98 / 0.99 | A 67% / 33% |
| n_features | 1000.0 | 0.88 / 0.95 | A 100% / 0% | 0.95 / 0.98 | A 67% / 33% | 0.97 / 0.99 | A 100% / 33% |
| n_features | 2000.0 | 0.87 / 0.95 | A 67% / 33% | 0.95 / 0.98 | R 33% / 0% | 0.98 / 0.99 | R 33% / 33% |
| n_features | 5000.0 | 0.86 / 0.95 | A 67% / 33% | 0.95 / 0.98 | A 67% / 33% | 0.97 / 0.99 | A 67% / 67% |
| n_pool | 100.0 | 0.81 / 0.94 | R 0% / 0% | 0.93 / 0.98 | R 0% / 0% | 0.97 / 0.99 | R 0% / 0% |
| n_pool | 250.0 | 0.87 / 0.95 | A 67% / 33% | 0.95 / 0.98 | R 33% / 0% | 0.98 / 0.99 | R 33% / 33% |
| n_pool | 500.0 | 0.94 / 0.98 | R 0% / 0% | 0.97 / 0.99 | A 100% / 100% | 0.99 / 0.99 | A 100% / 100% |

**One-factor effects (n_informative = 10).** **Pool size is the strongest factor.** With 100 pool samples nothing can be hardened (0% success): after the N >= 50 floor there is no room for selection. With 500 pool samples STG hardens 3 of 3 seeds at class_sep = 1.4 and 1.8 also on holdout, with holdout $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ of about 0.57 and N of 70 to 115. **n_clusters_per_class** changes the geometry most: with 8 clusters per class (and with 4 clusters at class_sep = 1.0) the Baseline GT oracle falls below 0.90 (regime W), and FS recovery falls to 0.60 to 0.70 even without hardening. The dataset is then hard by construction, not by sample selection. **n_redundant** raises $\mathrm{AUC}_{\mathrm{all}}$ (more copies of the signal: 0.63 -> 0.77 at class_sep = 1.0), but the hardening success does not fall; with 10 redundant features STG even succeeds more often (redundant features count as FS misses). **flip_y** (label noise) helps hardening: success on test rises from 44% (no noise) to 100% (10% flipped labels), because noisy samples give the optimizer more ways to break FS. **n_features** has a small effect: more noise columns lower $\mathrm{AUC}_{\mathrm{all}}$ (depth-3 trees pick noise more often), so P = 500 has $\mathrm{AUC}_{\mathrm{all}}$ = 0.76 to 0.92 and is harder to harden at low separation.

**Parameters not swept.** `n_repeated` (exact copies, which only add duplicate GT columns), `hypercube` (fixed to True by our generator), `shift` / `scale` (trees are invariant to them), and `weights` (class imbalance, already limited by the 0.40 balance constraint).

## 5. Real-World Benchmark Results (Part C)

**Setup.** RELATHE (1427 x 4322), PCMAC (1943 x 3289) and BASEHOCK (1993 x 4862) are binary bag-of-words text datasets. For each seed: pool 400, test 400, holdout = the rest (627 to 1193 samples). The **Pseudo-GT** is the top-k feature set (k = 10 or 20) of the full-data selector with the best 5-fold CV AUC (ExtraTrees importance, L1-LinearSVC or mutual information). It is fixed over seeds. Methods: Baseline, Random Peeling, SA, GA and STG with $\mathrm{Cost}_1$ (Sections 5.1 to 5.2) and with the legacy cost (Section 5.3), oracle floor $\mathrm{AUC}_{\mathrm{Pseudo\_GT}} \ge 0.85$, and 20 size-matched controls each.

**Table 15. Pseudo-GT extraction and baseline oracle check.**

| Dataset | k | Chosen selector | 5-fold CV AUC (ET / L1-SVC / MI) | Baseline AUC_PseudoGT (holdout) | Oracle >= 0.85 | Baseline AUC_all (holdout) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BASEHOCK | 10 | MutualInfo | 0.935 / 0.923 / 0.945 | 0.943 | Yes | 0.979 |
| BASEHOCK | 20 | MutualInfo | 0.973 / 0.973 / 0.978 | 0.976 | Yes | 0.979 |
| PCMAC | 10 | ExtraTrees | 0.908 / 0.899 / 0.880 | 0.902 | Yes | 0.902 |
| PCMAC | 20 | ExtraTrees | 0.955 / 0.938 / 0.923 | 0.952 | Yes | 0.902 |
| RELATHE | 10 | ExtraTrees | 0.760 / 0.698 / 0.722 | 0.754 | No | 0.893 |
| RELATHE | 20 | LinearSVC-L1 | 0.811 / 0.835 / 0.782 | 0.819 | No | 0.893 |

### 5.1 Size-neutral cost (Cost_1)

**Table 16. Real-world hardening with Cost_1 on the holdout split (seed means ± std). Recall: fraction of the Pseudo-GT that the winner selector finds.**

| Dataset | k | Method | N | AUC_all | AUC_PseudoGT | AUC_AFTER_FS | Recall of Pseudo-GT | Hard (holdout) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BASEHOCK | 10 | Baseline (Full N) | 400 ± 0 | 0.979 ± 0.004 | 0.943 ± 0.002 | 0.943 ± 0.005 (ANOVA) | 0.70 ± 0.00 | No |
| BASEHOCK | 10 | Random Peeling | 80 ± 0 | 0.921 ± 0.004 | 0.929 ± 0.007 | 0.842 ± 0.005 (ANOVA) | 0.53 ± 0.06 | No |
| BASEHOCK | 10 | SA | 298 ± 18 | 0.955 ± 0.011 | 0.942 ± 0.002 | 0.938 ± 0.006 (ANOVA) | 0.63 ± 0.06 | No |
| BASEHOCK | 10 | GA | 164 ± 9 | 0.835 ± 0.032 | 0.943 ± 0.001 | 0.856 ± 0.038 (LinearSVC) | 0.33 ± 0.06 | No |
| BASEHOCK | 10 | Sample STG (new) | 126 ± 17 | 0.739 ± 0.024 | 0.933 ± 0.009 | 0.701 ± 0.057 (LinearSVC) | 0.17 ± 0.06 | No |
| BASEHOCK | 20 | Baseline (Full N) | 400 ± 0 | 0.979 ± 0.004 | 0.976 ± 0.001 | 0.969 ± 0.003 (ANOVA) | 0.68 ± 0.06 | No |
| BASEHOCK | 20 | Random Peeling | 80 ± 0 | 0.921 ± 0.004 | 0.966 ± 0.005 | 0.899 ± 0.008 (ANOVA) | 0.45 ± 0.05 | No |
| BASEHOCK | 20 | SA | 294 ± 16 | 0.953 ± 0.008 | 0.975 ± 0.003 | 0.955 ± 0.013 (ANOVA) | 0.62 ± 0.03 | No |
| BASEHOCK | 20 | GA | 172 ± 13 | 0.828 ± 0.046 | 0.972 ± 0.002 | 0.853 ± 0.020 (LinearSVC) | 0.20 ± 0.00 | No |
| BASEHOCK | 20 | Sample STG (new) | 137 ± 16 | 0.719 ± 0.048 | 0.963 ± 0.002 | 0.772 ± 0.019 (LinearSVC) | 0.17 ± 0.03 | No |
| PCMAC | 10 | Baseline (Full N) | 400 ± 0 | 0.902 ± 0.008 | 0.902 ± 0.005 | 0.904 ± 0.004 (ANOVA) | 0.70 ± 0.20 | No |
| PCMAC | 10 | Random Peeling | 80 ± 0 | 0.809 ± 0.054 | 0.902 ± 0.001 | 0.840 ± 0.048 (ANOVA) | 0.37 ± 0.06 | No |
| PCMAC | 10 | SA | 292 ± 35 | 0.858 ± 0.010 | 0.902 ± 0.005 | 0.887 ± 0.008 (ExtraTrees) | 0.53 ± 0.15 | No |
| PCMAC | 10 | GA | 167 ± 3 | 0.728 ± 0.007 | 0.892 ± 0.004 | 0.735 ± 0.061 (LinearSVC) | 0.20 ± 0.10 | No |
| PCMAC | 10 | Sample STG (new) | 167 ± 47 | 0.754 ± 0.005 | 0.893 ± 0.012 | 0.690 ± 0.040 (LinearSVC) | 0.17 ± 0.12 | No |
| PCMAC | 20 | Baseline (Full N) | 400 ± 0 | 0.902 ± 0.008 | 0.952 ± 0.002 | 0.942 ± 0.002 (ANOVA) | 0.80 ± 0.05 | No |
| PCMAC | 20 | Random Peeling | 80 ± 0 | 0.809 ± 0.054 | 0.938 ± 0.005 | 0.847 ± 0.044 (ANOVA) | 0.38 ± 0.15 | No |
| PCMAC | 20 | SA | 298 ± 8 | 0.863 ± 0.017 | 0.950 ± 0.003 | 0.912 ± 0.006 (ExtraTrees) | 0.62 ± 0.03 | No |
| PCMAC | 20 | GA | 159 ± 5 | 0.765 ± 0.015 | 0.940 ± 0.005 | 0.776 ± 0.047 (LinearSVC) | 0.18 ± 0.06 | No |
| PCMAC | 20 | Sample STG (new) | 145 ± 82 | 0.661 ± 0.021 | 0.924 ± 0.035 | 0.723 ± 0.057 (LinearSVC) | 0.17 ± 0.12 | No |
| RELATHE | 10 | Baseline (Full N) | 400 ± 0 | 0.893 ± 0.010 | 0.754 ± 0.005 | 0.747 ± 0.030 (LinearSVC) | 0.13 ± 0.06 | No |
| RELATHE | 10 | Random Peeling | 93 ± 23 | 0.807 ± 0.016 | 0.739 ± 0.020 | 0.686 ± 0.017 (ExtraTrees) | 0.17 ± 0.06 | No |
| RELATHE | 10 | SA | 309 ± 11 | 0.818 ± 0.024 | 0.753 ± 0.019 | 0.727 ± 0.016 (ANOVA) | 0.43 ± 0.06 | No |
| RELATHE | 10 | GA | 176 ± 17 | 0.723 ± 0.057 | 0.747 ± 0.031 | 0.735 ± 0.037 (LinearSVC) | 0.20 ± 0.00 | No |
| RELATHE | 10 | Sample STG (new) | 130 ± 16 | 0.671 ± 0.090 | 0.755 ± 0.007 | 0.659 ± 0.118 (LinearSVC) | 0.20 ± 0.20 | No |
| RELATHE | 20 | Baseline (Full N) | 400 ± 0 | 0.893 ± 0.010 | 0.819 ± 0.012 | 0.798 ± 0.006 (ExtraTrees) | 0.17 ± 0.06 | No |
| RELATHE | 20 | Random Peeling | 93 ± 23 | 0.807 ± 0.016 | 0.791 ± 0.006 | 0.728 ± 0.031 (LinearSVC) | 0.07 ± 0.03 | No |
| RELATHE | 20 | SA | 317 ± 17 | 0.838 ± 0.024 | 0.816 ± 0.014 | 0.812 ± 0.006 (ExtraTrees) | 0.15 ± 0.05 | No |
| RELATHE | 20 | GA | 177 ± 12 | 0.722 ± 0.024 | 0.824 ± 0.010 | 0.738 ± 0.016 (LinearSVC) | 0.10 ± 0.05 | No |
| RELATHE | 20 | Sample STG (new) | 144 ± 2 | 0.684 ± 0.064 | 0.820 ± 0.004 | 0.679 ± 0.019 (LinearSVC) | 0.12 ± 0.08 | No |

![Figure 6. Real-world hardening with Cost_1 on holdout (mean of 3 seeds): AUC_all, strongest-selector AUC_AFTER_FS and AUC_Pseudo_GT per method.](../output/phase_6_0_1/report_plots/realworld_holdout.png)

**Table 17. Real-world, Cost_1: method vs. size-matched control (strongest-selector AUC_AFTER_FS).**

| Track | Cost | Method | AUC_FS opt / ctrl (holdout) | Delta (holdout) | Fisher p test | Fisher p holdout | Selection share (holdout) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BASEHOCK | k=10 | Peeling | 0.852 / 0.898 | -0.045 | 0.052 | 0.023 | 50% | adversarial |
| BASEHOCK | k=10 | SA | 0.938 / 0.941 | -0.003 | 0.100 | 0.116 | 59% | size |
| BASEHOCK | k=10 | GA | 0.868 / 0.926 | -0.058 | 0.006 | 0.006 | 76% | adversarial |
| BASEHOCK | k=10 | STG | 0.727 / 0.920 | -0.193 | 0.006 | 0.006 | 89% | adversarial |
| BASEHOCK | k=20 | Peeling | 0.913 / 0.928 | -0.015 | 0.160 | 0.152 | 27% | size |
| BASEHOCK | k=20 | SA | 0.958 / 0.967 | -0.008 | 0.017 | 0.058 | 74% | test-only |
| BASEHOCK | k=20 | GA | 0.855 / 0.958 | -0.102 | 0.006 | 0.006 | 90% | adversarial |
| BASEHOCK | k=20 | STG | 0.772 / 0.949 | -0.177 | 0.006 | 0.006 | 90% | adversarial |
| PCMAC | k=10 | Peeling | 0.840 / 0.823 | +0.017 | 0.758 | 0.712 | none | size |
| PCMAC | k=10 | SA | 0.889 / 0.901 | -0.012 | 0.058 | 0.045 | 79% | adversarial |
| PCMAC | k=10 | GA | 0.771 / 0.870 | -0.099 | 0.013 | 0.006 | 74% | adversarial |
| PCMAC | k=10 | STG | 0.701 / 0.869 | -0.168 | 0.006 | 0.006 | 82% | adversarial |
| PCMAC | k=20 | Peeling | 0.849 / 0.839 | +0.010 | 0.776 | 0.746 | none | size |
| PCMAC | k=20 | SA | 0.916 / 0.930 | -0.015 | 0.010 | 0.006 | 53% | adversarial |
| PCMAC | k=20 | GA | 0.794 / 0.894 | -0.100 | 0.006 | 0.006 | 67% | adversarial |
| PCMAC | k=20 | STG | 0.730 / 0.864 | -0.134 | 0.006 | 0.010 | 63% | adversarial |
| RELATHE | k=10 | Peeling | 0.698 / 0.705 | -0.007 | 0.736 | 0.443 | 12% | size |
| RELATHE | k=10 | SA | 0.745 / 0.752 | -0.007 | 0.712 | 0.160 | 88% | size |
| RELATHE | k=10 | GA | 0.736 / 0.750 | -0.013 | 0.068 | 0.193 | 80% | size |
| RELATHE | k=10 | STG | 0.674 / 0.743 | -0.069 | 0.017 | 0.135 | 88% | test-only |
| RELATHE | k=20 | Peeling | 0.728 / 0.751 | -0.023 | 0.205 | 0.121 | 32% | size |
| RELATHE | k=20 | SA | 0.822 / 0.811 | +0.012 | 0.904 | 0.857 | none | size |
| RELATHE | k=20 | GA | 0.738 / 0.790 | -0.052 | 0.006 | 0.010 | 82% | adversarial |
| RELATHE | k=20 | STG | 0.699 / 0.784 | -0.085 | 0.006 | 0.006 | 84% | adversarial |

### 5.2 Reading the Cost_1 results

**Reading the results.** (1) **STG is the strongest method on every dataset.** It gives the lowest $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ on holdout in all 6 cases and the lowest $\mathrm{AUC}_{\mathrm{all}}$ in 5 of 6 (GA is lower on PCMAC, k = 10), and its effect is much larger than for random subsets of the same size (Delta -0.07 to -0.19). GA is second and also mostly adversarial. SA, as in Part A, stays near the full pool. Random Peeling lowers the AUCs mainly through sample size. (2) **The Pseudo-GT signal is kept.** $\mathrm{AUC}_{\mathrm{Pseudo\_GT}}$ after STG is within 0.03 of the Baseline in every case. At the same time, the FS selectors find only about 17% of the Pseudo-GT features (Baseline: 70 to 80% on PCMAC and BASEHOCK). STG keeps the samples on which the Pseudo-GT words still separate the classes, and removes the samples that make them stand out for a univariate or linear selector. (3) **Why not fully Hard?** With k = 10 (BASEHOCK, PCMAC) the remaining excess is $\mathrm{AUC}_{\mathrm{all}}$ (0.74 to 0.75): a classifier on all words has many redundant, correlated clues, so one removed clue is replaced by another. With k = 20 the excess is FS recovery (0.77 BASEHOCK, 0.72 PCMAC), again through LinearSVC, the selector that the in-loop ANOVA check does not see. (4) **RELATHE.** The Pseudo-GT is weak on this dataset (0.819 at k = 20 and 0.754 at k = 10, below the 0.85 floor), so the oracle condition already fails at full N, and the gt_penalty cannot be met by any mask. This agrees with the Report 1 finding that RELATHE has no compact, strong feature set. Compared with Report 1, the picture is better: there, SA and GA could only lower $\mathrm{AUC}_{\mathrm{all}}$ to 0.86 to 0.87, and lower values destroyed the empirical GT. Here, STG lowers $\mathrm{AUC}_{\mathrm{all}}$ to 0.684 and $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ to 0.679, while $\mathrm{AUC}_{\mathrm{Pseudo\_GT}}$ stays at 0.820 (Baseline 0.819). The signal is no longer destroyed; it was never above 0.85 in the first place. **Caveats.** The Pseudo-GT is chosen on the full dataset (as specified), so it has seen the holdout samples; the oracle numbers are slightly optimistic. Slashdot is not available locally and was not run.

### 5.3 Legacy cost on real data

**Table 18. Real data: legacy cost vs. Cost_1 for SA, GA and STG (holdout seed means; verdict against 20 size-matched controls).**

| Dataset | k | Method | Cost | N | AUC_all | AUC_AFTER_FS | AUC_PseudoGT | Hard (holdout) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BASEHOCK | 10 | SA | Legacy cost (+N) | 190 ± 23 | 0.891 | 0.892 | 0.942 | No | test-only |
| BASEHOCK | 10 | SA | Cost_1 (size-neutral) | 298 ± 18 | 0.955 | 0.938 | 0.942 | No | size |
| BASEHOCK | 10 | GA | Legacy cost (+N) | 136 ± 5 | 0.788 | 0.837 | 0.936 | No | adversarial |
| BASEHOCK | 10 | GA | Cost_1 (size-neutral) | 164 ± 9 | 0.835 | 0.856 | 0.943 | No | adversarial |
| BASEHOCK | 10 | Sample STG (new) | Legacy cost (+N) | 50 ± 0 | 0.656 | 0.628 | 0.937 | Yes | adversarial |
| BASEHOCK | 10 | Sample STG (new) | Cost_1 (size-neutral) | 126 ± 17 | 0.739 | 0.701 | 0.933 | No | adversarial |
| BASEHOCK | 20 | SA | Legacy cost (+N) | 166 ± 11 | 0.887 | 0.922 | 0.974 | No | adversarial |
| BASEHOCK | 20 | SA | Cost_1 (size-neutral) | 294 ± 16 | 0.953 | 0.955 | 0.975 | No | test-only |
| BASEHOCK | 20 | GA | Legacy cost (+N) | 133 ± 13 | 0.814 | 0.884 | 0.971 | No | adversarial |
| BASEHOCK | 20 | GA | Cost_1 (size-neutral) | 172 ± 13 | 0.828 | 0.853 | 0.972 | No | adversarial |
| BASEHOCK | 20 | Sample STG (new) | Legacy cost (+N) | 50 ± 0 | 0.670 | 0.691 | 0.955 | Yes | adversarial |
| BASEHOCK | 20 | Sample STG (new) | Cost_1 (size-neutral) | 137 ± 16 | 0.719 | 0.772 | 0.963 | No | adversarial |
| PCMAC | 10 | SA | Legacy cost (+N) | 177 ± 20 | 0.824 | 0.821 | 0.895 | No | size |
| PCMAC | 10 | SA | Cost_1 (size-neutral) | 292 ± 35 | 0.858 | 0.887 | 0.902 | No | adversarial |
| PCMAC | 10 | GA | Legacy cost (+N) | 129 ± 4 | 0.736 | 0.729 | 0.890 | No | adversarial |
| PCMAC | 10 | GA | Cost_1 (size-neutral) | 167 ± 3 | 0.728 | 0.735 | 0.892 | No | adversarial |
| PCMAC | 10 | Sample STG (new) | Legacy cost (+N) | 50 ± 0 | 0.668 | 0.573 | 0.895 | Yes | adversarial |
| PCMAC | 10 | Sample STG (new) | Cost_1 (size-neutral) | 167 ± 47 | 0.754 | 0.690 | 0.893 | No | adversarial |
| PCMAC | 20 | SA | Legacy cost (+N) | 183 ± 22 | 0.774 | 0.803 | 0.947 | No | adversarial |
| PCMAC | 20 | SA | Cost_1 (size-neutral) | 298 ± 8 | 0.863 | 0.912 | 0.950 | No | adversarial |
| PCMAC | 20 | GA | Legacy cost (+N) | 128 ± 10 | 0.693 | 0.761 | 0.941 | No | adversarial |
| PCMAC | 20 | GA | Cost_1 (size-neutral) | 159 ± 5 | 0.765 | 0.776 | 0.940 | No | adversarial |
| PCMAC | 20 | Sample STG (new) | Legacy cost (+N) | 50 ± 0 | 0.616 | 0.647 | 0.926 | Yes | adversarial |
| PCMAC | 20 | Sample STG (new) | Cost_1 (size-neutral) | 145 ± 82 | 0.661 | 0.723 | 0.924 | No | adversarial |
| RELATHE | 10 | SA | Legacy cost (+N) | 236 ± 9 | 0.790 | 0.741 | 0.756 | No | size |
| RELATHE | 10 | SA | Cost_1 (size-neutral) | 309 ± 11 | 0.818 | 0.727 | 0.753 | No | size |
| RELATHE | 10 | GA | Legacy cost (+N) | 120 ± 20 | 0.707 | 0.658 | 0.747 | No | adversarial |
| RELATHE | 10 | GA | Cost_1 (size-neutral) | 176 ± 17 | 0.723 | 0.735 | 0.747 | No | size |
| RELATHE | 10 | Sample STG (new) | Legacy cost (+N) | 54 ± 5 | 0.610 | 0.612 | 0.753 | No | size |
| RELATHE | 10 | Sample STG (new) | Cost_1 (size-neutral) | 130 ± 16 | 0.671 | 0.659 | 0.755 | No | test-only |
| RELATHE | 20 | SA | Legacy cost (+N) | 239 ± 7 | 0.798 | 0.787 | 0.824 | No | size |
| RELATHE | 20 | SA | Cost_1 (size-neutral) | 317 ± 17 | 0.838 | 0.812 | 0.816 | No | size |
| RELATHE | 20 | GA | Legacy cost (+N) | 138 ± 21 | 0.725 | 0.736 | 0.820 | No | adversarial |
| RELATHE | 20 | GA | Cost_1 (size-neutral) | 177 ± 12 | 0.722 | 0.738 | 0.824 | No | adversarial |
| RELATHE | 20 | Sample STG (new) | Legacy cost (+N) | 50 ± 0 | 0.611 | 0.643 | 0.827 | No | adversarial |
| RELATHE | 20 | Sample STG (new) | Cost_1 (size-neutral) | 144 ± 2 | 0.684 | 0.679 | 0.820 | No | adversarial |

**Table 19. Real-world, legacy cost: method vs. size-matched control (strongest-selector AUC_AFTER_FS).**

| Track | Cost | Method | AUC_FS opt / ctrl (holdout) | Delta (holdout) | Fisher p test | Fisher p holdout | Selection share (holdout) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BASEHOCK | k=10 | Peeling | 0.852 / 0.898 | -0.045 | 0.052 | 0.023 | 50% | adversarial |
| BASEHOCK | k=10 | SA | 0.911 / 0.931 | -0.020 | 0.043 | 0.056 | 62% | test-only |
| BASEHOCK | k=10 | GA | 0.841 / 0.922 | -0.081 | 0.006 | 0.006 | 79% | adversarial |
| BASEHOCK | k=10 | STG | 0.644 / 0.854 | -0.209 | 0.006 | 0.006 | 70% | adversarial |
| BASEHOCK | k=20 | Peeling | 0.913 / 0.928 | -0.015 | 0.160 | 0.152 | 27% | size |
| BASEHOCK | k=20 | SA | 0.923 / 0.955 | -0.032 | 0.006 | 0.010 | 68% | adversarial |
| BASEHOCK | k=20 | GA | 0.884 / 0.946 | -0.062 | 0.006 | 0.006 | 72% | adversarial |
| BASEHOCK | k=20 | STG | 0.701 / 0.893 | -0.192 | 0.006 | 0.006 | 71% | adversarial |
| PCMAC | k=10 | Peeling | 0.840 / 0.823 | +0.017 | 0.758 | 0.712 | none | size |
| PCMAC | k=10 | SA | 0.838 / 0.879 | -0.041 | 0.089 | 0.085 | 62% | size |
| PCMAC | k=10 | GA | 0.757 / 0.859 | -0.102 | 0.006 | 0.006 | 69% | adversarial |
| PCMAC | k=10 | STG | 0.574 / 0.778 | -0.204 | 0.010 | 0.006 | 62% | adversarial |
| PCMAC | k=20 | Peeling | 0.849 / 0.839 | +0.010 | 0.776 | 0.746 | none | size |
| PCMAC | k=20 | SA | 0.809 / 0.903 | -0.093 | 0.006 | 0.010 | 70% | adversarial |
| PCMAC | k=20 | GA | 0.763 / 0.873 | -0.111 | 0.006 | 0.006 | 61% | adversarial |
| PCMAC | k=20 | STG | 0.668 / 0.785 | -0.118 | 0.013 | 0.010 | 43% | adversarial |
| RELATHE | k=10 | Peeling | 0.698 / 0.705 | -0.007 | 0.736 | 0.443 | 12% | size |
| RELATHE | k=10 | SA | 0.745 / 0.761 | -0.016 | 0.198 | 0.098 | 196% | size |
| RELATHE | k=10 | GA | 0.661 / 0.739 | -0.078 | 0.010 | 0.048 | 85% | adversarial |
| RELATHE | k=10 | STG | 0.622 / 0.681 | -0.059 | 0.231 | 0.058 | 45% | size |
| RELATHE | k=20 | Peeling | 0.728 / 0.751 | -0.023 | 0.205 | 0.121 | 32% | size |
| RELATHE | k=20 | SA | 0.797 / 0.806 | -0.009 | 0.211 | 0.260 | 225% | size |
| RELATHE | k=20 | GA | 0.736 / 0.780 | -0.044 | 0.028 | 0.039 | 68% | adversarial |
| RELATHE | k=20 | STG | 0.643 / 0.716 | -0.074 | 0.048 | 0.036 | 47% | adversarial |

**Reading the legacy results.** (1) **STG goes to N = 50 and becomes Hard on holdout** on BASEHOCK k = 10, BASEHOCK k = 20, PCMAC k = 10, PCMAC k = 20. The clearest case is PCMAC (k = 10): $\mathrm{AUC}_{\mathrm{all}}$ 0.902 -> 0.668, $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ 0.904 -> 0.573, $\mathrm{AUC}_{\mathrm{Pseudo\_GT}}$ 0.902 -> 0.895, while random 50-sample masks give 0.778 (Fisher p = 0.006). The Pseudo-GT oracle survives the collapse to N = 50 on real data (at most 0.03 below the Baseline), unlike Model 3, because a few strong words still separate the classes on a small, well-chosen sample. (2) **GA and SA do not collapse to N = 50 on real data** even with the legacy cost (GA about 120 to 140, SA about 165 to 240): with a 400-sample pool, their budget is too small to remove the remaining samples while staying feasible (GA starts from random masks with about 200 samples; SA is often never feasible on BASEHOCK and RELATHE). They are therefore not Hard, but GA is adversarial in every case. (3) **RELATHE** stays below the Pseudo-GT floor (0.75 / 0.82) with every cost, so no mask can be Hard there. (4) **Cost_1 vs. legacy:** Cost_1 keeps 2.5 to 3.5 times more samples with STG and brings $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ to 0.66 to 0.77; the legacy cost gets below 0.70 at the price of N = 50. The size-matched controls show that a large part of the drop is selection in both cases (43 to 71% for STG with the legacy cost).

## 6. Theoretical Synthesis, Discussion and Roadmap

### 6.1 What we learned

- **Gradient-based sample selection is the most effective attack so far, under every cost.** STG is adversarial (better than random subsets of the same size, on data the search never saw) in 8 of 9 synthetic track x cost cases and in most real cases, with about 40 true-cost evaluations. SA and GA need 1000 to 2050. The reason is structural: the gradient of the surrogate tells each gate how it moves FS recovery and GT recovery at the same time, while SA and GA flip random bits and must find the useful flips by chance.
- **Two sources of hardness, now separated.** The complete cost comparison shows that a hardened dataset can be hard for two reasons: the number of samples (any 50-sample subset of a 5000-feature problem is hard for FS) and the choice of samples (adversarial selection). The legacy cost uses both and gives the first Hard holdout results (Madelon, BASEHOCK, PCMAC, all with STG at N = 50). The size-neutral costs use only the second; the selection effect is clean (83 to 94% of the drop for STG), but it is not yet strong enough to reach the Hard criterion with 150 to 190 samples.
- **Part of the hardness of Reports 4 and 5 was the N = 50 floor.** The legacy arm reproduces Report 5 exactly, and its SA / GA masks are mostly not different from random masks of the same size on Models 1 and 3. Only STG adds a significant selection effect on top of the size effect on all three models.
- **The in-loop FS proxy is the main weak point of the size-neutral costs.** All methods are optimized against ANOVA only. ANOVA becomes blind on the hardened masks (low Pseudo-GT recall), but LinearSVC (and sometimes ExtraTrees importance) still recovers 0.72 to 0.92. A hard benchmark must be hard for every reasonable selector, so the search must see them.
- **The phase diagram explains which datasets can be hardened.** Hardening needs (i) a strong GT oracle, (ii) a weak full-feature classifier ($\mathrm{AUC}_{\mathrm{all}} < 0.70$), and (iii) enough pool samples above the N = 50 floor. Madelon with class_sep <= 1.0 satisfies all three; class_sep >= 1.4 breaks (ii) through super-features; many clusters per class break (i); a small pool breaks (iii). Model 3 breaks (i) as soon as N is small: its 5 GT features need more than 50 samples for a 0.90 oracle on holdout.
- **Link to the hard regime of sparse detection.** As in Report 5, sample selection can push an easy instance towards the computationally hard regime (Brennan, Bresler and Huleihel, 2018) only when the planted signal is not too strong. In Madelon terms, class_sep plays the role of the signal strength: above about 1.4 single coordinates carry the signal, and no sub-sample of reasonable size can hide them.

### 6.2 Limitations

- Three seeds per configuration: the minimum Fisher p is 0.006, and single grid cells (3 seeds) are noisy. Verdicts near p = 0.05 are not stable: GA on Madelon with the legacy cost moves from p = 0.036 (Report 5 controls) to 0.056 (Phase 6 controls) only through a different random draw of the controls.
- The STG surrogate (kernel ridge, soft ANOVA) is not ExtraTrees. The true-cost check makes the reported numbers correct, but the gradient can point in a direction that ExtraTrees does not follow.
- Real data: the Pseudo-GT is selector-dependent and was chosen on the full data; RELATHE does not satisfy the oracle floor at k = 10 or 20. Part B was run with $\mathrm{Cost}_1$ only.

### 6.3 Roadmap

1. **Close the proxy gap.** In-loop $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ = max over ANOVA, L1-LinearSVC and ExtraTrees (for SA and GA, on a cached subset of candidates); for STG add a soft L1-linear surrogate next to the soft ANOVA term. This is the most likely way to make the size-neutral costs reach Hard.
2. **An intermediate size floor.** The legacy cost always ends at the N = 50 floor. A Cost_1 run with a higher floor (for example N >= 100) would show how much of the legacy hardness survives at a larger, more useful dataset size.
3. **STG with a hold-in validation split.** Train the gates on one half of the test split and choose the mask on the other half, to reduce the test-to-holdout gap.
4. **Hybrid STG + GA.** Seed the GA population with STG masks (different thresholds and seeds), then polish with the true cost.
5. **Larger pools.** Part B shows that a 500-sample pool makes hardening transfer to holdout. Repeat Part A with pool = 500.
6. **Real data.** Choose the Pseudo-GT on the pool only (no holdout leakage); add k = 50 for RELATHE so that the oracle floor can hold; add Slashdot once a local copy is available.

## Appendix A. Cost_2 calibration (seed 41, GA 30 x 20 and STG)

| Track | lambda_size | Method | N | In-loop feasible | AUC_AFTER_FS strongest (test / holdout) | AUC_gt (test) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | 0.1 | GA | 105 | Yes | 0.840 / 0.814 | 0.921 |
| Model 1 (Spiked Covariance) | 0.1 | Sample STG (new) | 154 | Yes | 0.776 / 0.735 | 0.902 |
| Model 1 (Spiked Covariance) | 0.25 | GA | 120 | Yes | 0.883 / 0.859 | 0.911 |
| Model 1 (Spiked Covariance) | 0.25 | Sample STG (new) | 153 | Yes | 0.870 / 0.841 | 0.903 |
| Model 1 (Spiked Covariance) | 0.5 | GA | 122 | Yes | 0.873 / 0.846 | 0.911 |
| Model 1 (Spiked Covariance) | 0.5 | Sample STG (new) | 169 | Yes | 0.829 / 0.855 | 0.907 |
| Model 2 (Madelon) | 0.1 | GA | 88 | No | 0.863 / 0.881 | 0.956 |
| Model 2 (Madelon) | 0.1 | Sample STG (new) | 142 | Yes | 0.764 / 0.790 | 0.966 |
| Model 2 (Madelon) | 0.25 | GA | 104 | No | 0.821 / 0.885 | 0.964 |
| Model 2 (Madelon) | 0.25 | Sample STG (new) | 144 | No | 0.745 / 0.816 | 0.972 |
| Model 2 (Madelon) | 0.5 | GA | 124 | No | 0.845 / 0.876 | 0.975 |
| Model 2 (Madelon) | 0.5 | Sample STG (new) | 159 | Yes | 0.762 / 0.851 | 0.968 |

## Appendix B. Reproduction

```
./run_phase600.sh calib          # lambda_size calibration (seed 41)
./run_phase600.sh A1             # Part A, Cost_1 (Models 1, 2 x 3 seeds)
./run_phase600.sh A2 0.5         # Part A, Cost_2, lambda_size = 0.5
./run_phase600.sh C              # Part C, Cost_1, 3 datasets x k in {10, 20} x 3 seeds
./.venv/bin/python run_phase_6_0_0_madelon_grid.py --grid core
./.venv/bin/python run_phase_6_0_0_madelon_grid.py --grid secondary
./run_phase601.sh L              # 6.0.1: legacy cost, Models 1-3, all methods incl. STG
./run_phase601.sh M3             # 6.0.1: Model 3 with Cost_1 and Cost_2
./run_phase601.sh CL             # 6.0.1: real data with the legacy cost
./.venv/bin/python build_report_6_0_1.py
```

Outputs: `output/phase_6_0_0/` (Phase 6.0.0 runs) and `output/phase_6_0_1/` (new runs and `report_plots/`).

## Appendix C. Legacy cost: full per-method tables

**Table 20. Model 1 (Spiked Covariance), Legacy cost (+N): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200 ± 0 | 0.556 ± 0.050 | 0.889 ± 0.027 | 0.846 ± 0.093 (LinearSVC) | 0.533 ± 0.063 | 0.894 ± 0.034 | 0.854 ± 0.086 | No / No |
| Random Peeling | 127 ± 61 | 0.581 ± 0.052 | 0.872 ± 0.017 | 0.790 ± 0.034 (LinearSVC) | 0.532 ± 0.047 | 0.874 ± 0.028 | 0.792 ± 0.056 | No / No |
| Peeling Control | 127 ± 61 | 0.558 ± 0.026 | 0.881 ± 0.017 | 0.809 ± 0.060 (LinearSVC) | 0.524 ± 0.034 | 0.884 ± 0.023 | 0.816 ± 0.053 | No / No |
| SA | 81 ± 54 | 0.540 ± 0.038 | 0.904 ± 0.002 | 0.752 ± 0.099 (LinearSVC) | 0.536 ± 0.032 | 0.878 ± 0.052 | 0.784 ± 0.087 | No / No |
| SA Control | 81 ± 54 | 0.520 ± 0.013 | 0.863 ± 0.037 | 0.752 ± 0.115 (LinearSVC) | 0.528 ± 0.035 | 0.866 ± 0.057 | 0.762 ± 0.126 | No / No |
| GA | 50 ± 0 | 0.496 ± 0.056 | 0.905 ± 0.004 | 0.698 ± 0.098 (LinearSVC) | 0.513 ± 0.021 | 0.884 ± 0.022 | 0.727 ± 0.096 | Yes / No |
| GA Control | 50 ± 0 | 0.526 ± 0.005 | 0.853 ± 0.027 | 0.731 ± 0.069 (LinearSVC) | 0.514 ± 0.008 | 0.851 ± 0.044 | 0.740 ± 0.079 | No / No |
| Sample STG (new) | 54 ± 7 | 0.545 ± 0.023 | 0.902 ± 0.019 | 0.575 ± 0.025 (LinearSVC) | 0.519 ± 0.041 | 0.880 ± 0.036 | 0.646 ± 0.076 | Yes / No |
| STG Control | 54 ± 7 | 0.534 ± 0.014 | 0.862 ± 0.026 | 0.750 ± 0.050 (LinearSVC) | 0.526 ± 0.007 | 0.864 ± 0.042 | 0.748 ± 0.063 | No / No |

**Table 21. Model 2 (Madelon), Legacy cost (+N): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 250 ± 0 | 0.678 ± 0.043 | 0.971 ± 0.008 | 0.940 ± 0.035 (ANOVA) | 0.690 ± 0.041 | 0.978 ± 0.005 | 0.940 ± 0.032 | No / No |
| Random Peeling | 58 ± 14 | 0.589 ± 0.049 | 0.934 ± 0.003 | 0.760 ± 0.046 (LinearSVC) | 0.562 ± 0.018 | 0.953 ± 0.016 | 0.794 ± 0.017 | No / No |
| Peeling Control | 58 ± 14 | 0.573 ± 0.034 | 0.944 ± 0.013 | 0.774 ± 0.045 (LinearSVC) | 0.580 ± 0.023 | 0.953 ± 0.013 | 0.793 ± 0.048 | No / No |
| SA | 118 ± 60 | 0.631 ± 0.086 | 0.955 ± 0.038 | 0.820 ± 0.171 (LinearSVC) | 0.632 ± 0.116 | 0.962 ± 0.026 | 0.834 ± 0.148 | No / No |
| SA Control | 118 ± 60 | 0.629 ± 0.089 | 0.953 ± 0.035 | 0.829 ± 0.121 (LinearSVC) | 0.640 ± 0.086 | 0.959 ± 0.023 | 0.842 ± 0.110 | No / No |
| GA | 55 ± 8 | 0.556 ± 0.023 | 0.945 ± 0.025 | 0.657 ± 0.052 (LinearSVC) | 0.555 ± 0.056 | 0.943 ± 0.022 | 0.702 ± 0.021 | Yes / No |
| GA Control | 55 ± 8 | 0.580 ± 0.057 | 0.938 ± 0.023 | 0.767 ± 0.076 (LinearSVC) | 0.578 ± 0.052 | 0.945 ± 0.022 | 0.786 ± 0.079 | No / No |
| Sample STG (new) | 50 ± 0 | 0.530 ± 0.026 | 0.934 ± 0.011 | 0.517 ± 0.067 (ExtraTrees) | 0.567 ± 0.026 | 0.950 ± 0.019 | 0.562 ± 0.097 | Yes / Yes |
| STG Control | 50 ± 0 | 0.562 ± 0.034 | 0.935 ± 0.028 | 0.776 ± 0.061 (LinearSVC) | 0.571 ± 0.024 | 0.944 ± 0.021 | 0.792 ± 0.064 | No / No |

**Table 22. Model 3 (Sparse Linear), Legacy cost (+N): seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**

| Method | N | AUC_all (test) | AUC_gt (test) | AUC_AFTER_FS (test) | AUC_all (holdout) | AUC_gt (holdout) | AUC_AFTER_FS (holdout) | Hard test / holdout |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Full N)** | 200 ± 0 | 0.600 ± 0.063 | 0.935 ± 0.007 | 0.935 ± 0.007 (LinearSVC) | 0.588 ± 0.055 | 0.928 ± 0.006 | 0.928 ± 0.006 | No / No |
| Random Peeling | 160 ± 20 | 0.568 ± 0.043 | 0.927 ± 0.007 | 0.927 ± 0.007 (LinearSVC) | 0.587 ± 0.073 | 0.915 ± 0.009 | 0.915 ± 0.009 | No / No |
| Peeling Control | 160 ± 20 | 0.568 ± 0.019 | 0.928 ± 0.009 | 0.906 ± 0.031 (LinearSVC) | 0.573 ± 0.024 | 0.920 ± 0.007 | 0.900 ± 0.026 | No / No |
| SA | 50 ± 0 | 0.539 ± 0.038 | 0.913 ± 0.015 | 0.534 ± 0.030 (ExtraTrees) | 0.527 ± 0.051 | 0.889 ± 0.007 | 0.534 ± 0.046 | Yes / No |
| SA Control | 50 ± 0 | 0.524 ± 0.019 | 0.897 ± 0.006 | 0.554 ± 0.020 (LinearSVC) | 0.521 ± 0.016 | 0.879 ± 0.003 | 0.544 ± 0.005 | No / No |
| GA | 50 ± 0 | 0.533 ± 0.004 | 0.915 ± 0.005 | 0.545 ± 0.062 (LinearSVC) | 0.508 ± 0.025 | 0.879 ± 0.029 | 0.527 ± 0.057 | Yes / No |
| GA Control | 50 ± 0 | 0.522 ± 0.019 | 0.893 ± 0.004 | 0.572 ± 0.020 (ANOVA) | 0.529 ± 0.005 | 0.883 ± 0.005 | 0.566 ± 0.008 | No / No |
| Sample STG (new) | 69 ± 22 | 0.483 ± 0.028 | 0.893 ± 0.010 | 0.479 ± 0.049 (ExtraTrees) | 0.530 ± 0.052 | 0.861 ± 0.019 | 0.534 ± 0.038 | No / No |
| STG Control | 69 ± 22 | 0.532 ± 0.023 | 0.904 ± 0.009 | 0.635 ± 0.065 (LinearSVC) | 0.538 ± 0.017 | 0.892 ± 0.004 | 0.630 ± 0.065 | Yes / No |

**Table 23. Reproduction check: legacy arm of Phase 6.0.1 vs. Report 5 (same evaluator, seeds and random streams; maximum absolute difference over seeds and selectors).**

| Track | Method | Max diff N | Max diff AUC (holdout) |
| :--- | :--- | :--- | :--- |
| Model 1 (Spiked Covariance) | Baseline (Full N) | 0 | 0.0e+00 |
| Model 1 (Spiked Covariance) | Random Peeling | 0 | 0.0e+00 |
| Model 1 (Spiked Covariance) | SA | 0 | 0.0e+00 |
| Model 1 (Spiked Covariance) | GA | 0 | 0.0e+00 |
| Model 2 (Madelon) | Baseline (Full N) | 0 | 0.0e+00 |
| Model 2 (Madelon) | Random Peeling | 0 | 3.2e-05 |
| Model 2 (Madelon) | SA | 0 | 0.0e+00 |
| Model 2 (Madelon) | GA | 0 | 3.2e-05 |
| Model 3 (Sparse Linear) | Baseline (Full N) | 0 | 0.0e+00 |
| Model 3 (Sparse Linear) | Random Peeling | 0 | 0.0e+00 |
| Model 3 (Sparse Linear) | SA | 0 | 0.0e+00 |
| Model 3 (Sparse Linear) | GA | 0 | 0.0e+00 |
