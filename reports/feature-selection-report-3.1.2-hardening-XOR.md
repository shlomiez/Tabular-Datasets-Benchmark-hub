# Report 3.1.2: Pure-Binary XOR Dimensionality Sweep (Early Stopping) & Discrete y_flip Sweep

Source: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/report_3_1_2_xor_benchmark/2026-08-26_01-24-26`

## Dataset generation

**Linear-SNR track (Track 1, `generate_linear_snr_dataset.py`, unchanged in this report):** iid Gaussian features `X_ij ~ N(0,1)`; a sparse coefficient vector `beta*` with `beta*_j = 1.0` on `n_active_features` ground-truth columns; a continuous latent score `y* = X @ beta* + w`, `w ~ N(0, sigma^2)` with `sigma` set so `std(signal)/std(noise) = snr`; and a median-threshold binarization `y = 1{y* >= median(y*)}`, which is exactly balanced because `n_samples` is even and `y*` is continuous. SNR is well-defined here because the underlying signal is a continuous quantity corrupted by additive Gaussian noise.

**XOR/parity track (Track 2, `generate_xor_parity_dataset.py`, fixed in this report):** `n_active_features` ground-truth columns (fixed at indices `0..n_active_features-1`) are drawn i.i.d. Bernoulli(0.5); the label is their exact parity (XOR), `y = (sum of active bits) mod 2`, so any strict subset of the active features carries zero marginal predictive value -- recovering the full active set is all-or-nothing. **Bug fix:** every remaining (distractor) column is now also drawn i.i.d. Bernoulli(0.5) -- previously distractor columns were continuous Gaussian noise while only the active columns were binary, a *continuous data-type leak* that let univariate/linear selectors (ANOVA, LinearSVC) partially separate active-from-distractor columns purely by numeric type rather than by the true parity signal. With all `P` columns now type-identical Bernoulli(0.5), any FS recovery power a selector shows must come from genuine parity signal, not a distributional artifact. Because a k-way parity has zero population marginal correlation between any single active bit and the label, this fix is expected to (and does) suppress the residual recovery that ANOVA/LinearSVC previously showed at low `P`.

The XOR track also gained an optional discrete label-noise knob, `y_flip_prob`: after computing the true parity, each label is independently flipped with probability `p` (`p=0.0` = noiseless signal, `p=0.5` = pure random noise). This is the discrete analogue of the continuous SNR knob used by the linear and spiked-covariance tracks, since XOR/parity features have no natural continuous signal-plus-noise decomposition of their own.

## Phase 2: Dimensionality sweep with early stopping

Fixed `N=200` (100 train / 100 test), `|GT|=3` (3-way parity), FS budget `k=|GT|=3` (exact signal matching, no budget-constrained scenario in this report). Swept `P in [10, 20, 40, 80, 160, 320]` (of the full planned `[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]`), 3 seeds (42, 43, 44) per `P`, scoring ANOVA / ExtraTrees / LinearSVC recovery of the true 3-feature support.

**Early-stopping rule:** stop as soon as two consecutive dimensionality increases both give a mean Recall or F1 <= 0.02 for every FS selector. Triggered: Two consecutive dimensionality increases (P=160, P=320) both had mean Recall or F1 <= 0.02 for every FS selector -- stopping the sweep early.

**Breaking point:** `P_max_viable = 40` -- the highest swept `P` where every FS selector's mean recall exceeds 0.1.

| P (features) | FS Selector | AUC_all | AUC_gt | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | ANOVA | 0.730 ± 0.113 | 1.000 ± 0.000 | 0.461 ± 0.020 | 0.222 ± 0.385 | 0.222 ± 0.385 | 0.222 ± 0.385 |
| 10 | ExtraTrees | 0.730 ± 0.113 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 10 | LinearSVC | 0.730 ± 0.113 | 1.000 ± 0.000 | 0.453 ± 0.011 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 20 | ANOVA | 0.564 ± 0.138 | 1.000 ± 0.000 | 0.437 ± 0.048 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 20 | ExtraTrees | 0.564 ± 0.138 | 1.000 ± 0.000 | 0.482 ± 0.063 | 0.444 ± 0.192 | 0.444 ± 0.192 | 0.444 ± 0.192 |
| 20 | LinearSVC | 0.564 ± 0.138 | 1.000 ± 0.000 | 0.502 ± 0.101 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 40 | ANOVA | 0.583 ± 0.011 | 1.000 ± 0.000 | 0.541 ± 0.081 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 40 | ExtraTrees | 0.583 ± 0.011 | 1.000 ± 0.000 | 0.563 ± 0.011 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 40 | LinearSVC | 0.583 ± 0.011 | 1.000 ± 0.000 | 0.580 ± 0.030 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 80 | ANOVA | 0.506 ± 0.055 | 1.000 ± 0.000 | 0.478 ± 0.072 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 80 | ExtraTrees | 0.506 ± 0.055 | 1.000 ± 0.000 | 0.461 ± 0.051 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 80 | LinearSVC | 0.506 ± 0.055 | 1.000 ± 0.000 | 0.483 ± 0.027 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 160 | ANOVA | 0.438 ± 0.029 | 1.000 ± 0.000 | 0.414 ± 0.063 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 160 | ExtraTrees | 0.438 ± 0.029 | 1.000 ± 0.000 | 0.414 ± 0.063 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 160 | LinearSVC | 0.438 ± 0.029 | 1.000 ± 0.000 | 0.495 ± 0.026 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 320 | ANOVA | 0.502 ± 0.085 | 1.000 ± 0.000 | 0.524 ± 0.072 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 320 | ExtraTrees | 0.502 ± 0.085 | 1.000 ± 0.000 | 0.540 ± 0.030 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 320 | LinearSVC | 0.502 ± 0.085 | 1.000 ± 0.000 | 0.458 ± 0.088 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Phase 3: Discrete y_flip (label-noise) sweep at P_max_viable

Dimensionality locked at `P = P_max_viable = 40`. Swept the label-flip probability `p in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]` across the same 3 seeds, scoring all three FS selectors at `k=|GT|=3`. `p=0.0` is a noiseless signal; `p=0.5` is pure random noise (zero signal). `AUC_gt` (oracle ExtraTrees on the true 3 active features) degrades monotonically from ~1.0 at `p=0.0` toward ~0.5 (chance) at `p=0.5`, confirming the flip knob behaves as a genuine SNR-degradation control even though the underlying features stay pure binary.

| y_flip p | FS Selector | AUC_all | AUC_gt | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000 | ANOVA | 0.583 ± 0.011 | 1.000 ± 0.000 | 0.541 ± 0.081 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.000 | ExtraTrees | 0.583 ± 0.011 | 1.000 ± 0.000 | 0.562 ± 0.010 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.000 | LinearSVC | 0.583 ± 0.011 | 1.000 ± 0.000 | 0.580 ± 0.030 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.050 | ANOVA | 0.568 ± 0.072 | 0.955 ± 0.033 | 0.551 ± 0.071 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.050 | ExtraTrees | 0.568 ± 0.072 | 0.955 ± 0.033 | 0.560 ± 0.073 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.050 | LinearSVC | 0.568 ± 0.072 | 0.955 ± 0.033 | 0.523 ± 0.056 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.100 | ANOVA | 0.553 ± 0.047 | 0.911 ± 0.018 | 0.533 ± 0.053 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.100 | ExtraTrees | 0.553 ± 0.047 | 0.911 ± 0.018 | 0.509 ± 0.028 | 0.333 ± 0.000 | 0.333 ± 0.000 | 0.333 ± 0.000 |
| 0.100 | LinearSVC | 0.553 ± 0.047 | 0.911 ± 0.018 | 0.548 ± 0.047 | 0.444 ± 0.192 | 0.444 ± 0.192 | 0.444 ± 0.192 |
| 0.150 | ANOVA | 0.552 ± 0.033 | 0.842 ± 0.077 | 0.560 ± 0.042 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.150 | ExtraTrees | 0.552 ± 0.033 | 0.842 ± 0.077 | 0.532 ± 0.038 | 0.333 ± 0.000 | 0.333 ± 0.000 | 0.333 ± 0.000 |
| 0.150 | LinearSVC | 0.552 ± 0.033 | 0.842 ± 0.077 | 0.541 ± 0.059 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.200 | ANOVA | 0.491 ± 0.040 | 0.793 ± 0.109 | 0.471 ± 0.079 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.200 | ExtraTrees | 0.491 ± 0.040 | 0.793 ± 0.109 | 0.474 ± 0.006 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.200 | LinearSVC | 0.491 ± 0.040 | 0.793 ± 0.109 | 0.477 ± 0.014 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
| 0.300 | ANOVA | 0.550 ± 0.025 | 0.736 ± 0.039 | 0.499 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.300 | ExtraTrees | 0.550 ± 0.025 | 0.736 ± 0.039 | 0.485 ± 0.039 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.300 | LinearSVC | 0.550 ± 0.025 | 0.736 ± 0.039 | 0.504 ± 0.061 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.400 | ANOVA | 0.532 ± 0.016 | 0.582 ± 0.001 | 0.526 ± 0.037 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.400 | ExtraTrees | 0.532 ± 0.016 | 0.582 ± 0.001 | 0.476 ± 0.041 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.400 | LinearSVC | 0.532 ± 0.016 | 0.582 ± 0.001 | 0.543 ± 0.032 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 0.500 | ANOVA | 0.521 ± 0.004 | 0.493 ± 0.046 | 0.510 ± 0.084 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.500 | ExtraTrees | 0.521 ± 0.004 | 0.493 ± 0.046 | 0.531 ± 0.066 | 0.111 ± 0.192 | 0.111 ± 0.192 | 0.111 ± 0.192 |
| 0.500 | LinearSVC | 0.521 ± 0.004 | 0.493 ± 0.046 | 0.486 ± 0.044 | 0.222 ± 0.192 | 0.222 ± 0.192 | 0.222 ± 0.192 |
