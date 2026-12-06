# Report 3.2.3 -- Spiked-Covariance Local-SNR Sigma Fix

## 1. Methodological Bug and Fix

**The bug.** `generate_spiked_covariance.py` calibrated the additive noise scale sigma so
that the *global* Frobenius-norm signal-to-noise ratio matched the requested value:

    sigma = ||V*rho||_F / (SNR * ||Z||_F)

`Z` is an `N x P` standard-Gaussian matrix (`P = 5000`), so `||Z||_F ~ sqrt(N*P) ~ 1000`,
while the signal `V*rho` is nonzero on only the 5 active (ground-truth) columns. Spreading
the noise-power budget over all 5000 columns while the signal occupies only 5 dilutes sigma
by a factor of roughly `sqrt(P / |active|) = sqrt(5000/5) = ~32x` in scale (~1000x in power)
relative to what the active columns alone would need. The result: even at a requested global
SNR of 0.01, the *local* SNR actually realized on the 5 active columns stayed high enough
that `AUC_gt` and FS recall remained flat (~0.95 AUC, ~0.73 recall) instead of decaying
toward chance -- an artifact of the calibration, not evidence that the hardening pipeline is
robust at low SNR.

**The fix.** Calibrate sigma on the active support columns only:

    sigma = ||V*rho_active||_F / (SNR * ||Z_active||_F)

where `V*rho_active` and `Z_active` are the `N x 5` slices of the signal and noise
restricted to the 5 ground-truth columns. This makes the requested SNR the actual
signal-to-noise ratio on the features that determine `y`, independent of `P`.

## 2. Corrected SNR Sweep Results

Spiked-covariance data, N=200 (100 train / 100 test), P=5000, 5 active features, SNR in
{5.0, 2.0, 1.0, 0.5, 0.1, 0.01}, 3 seeds (42, 43, 44), Scenario B (k=|GT|=5) exact-budget
FS over ANOVA / ExtraTrees / LinearSVC (best-of-three by held-out AUC). Values are
mean +/- std across seeds.

| SNR | AUC_all | AUC_AFTER_FS | Precision_FS | Recall_FS | AUC_gt |
| --- | --- | --- | --- | --- | --- |
| 5 | 0.566 ± 0.029 | 0.891 ± 0.055 | 0.667 ± 0.115 | 0.667 ± 0.115 | 0.921 ± 0.006 |
| 2 | 0.550 ± 0.030 | 0.795 ± 0.101 | 0.600 ± 0.200 | 0.600 ± 0.200 | 0.865 ± 0.022 |
| 1 | 0.531 ± 0.042 | 0.636 ± 0.079 | 0.333 ± 0.231 | 0.333 ± 0.231 | 0.806 ± 0.007 |
| 0.5 | 0.527 ± 0.039 | 0.570 ± 0.049 | 0.133 ± 0.115 | 0.133 ± 0.115 | 0.732 ± 0.014 |
| 0.1 | 0.520 ± 0.048 | 0.543 ± 0.071 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.577 ± 0.062 |
| 0.01 | 0.525 ± 0.038 | 0.514 ± 0.033 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.513 ± 0.030 |

Figure 1 (docx version only): 4-panel plot of AUC_all, AUC_gt, AUC_AFTER_FS, and
Recall_FS vs. SNR (log x-axis, mean +/- std over 3 seeds). Source PNG:
`/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/snr_local_fix_3_2_3/2026-08-27_00-34-23/plots/snr_local_fix_sweep.png`.

## 3. Analysis

With the fix, `AUC_gt` falls monotonically from 0.921 +/- 0.006 at SNR=5.0 to
0.513 +/- 0.030 at SNR=0.01 -- indistinguishable from random guessing (0.50) at the lowest
SNR, as expected once the active columns are genuinely noise-dominated. `Recall_FS` (and
`Precision_FS`, `F1_FS`, which are identical here since FS always returns exactly `k=|GT|=5`
features) falls from 0.667 +/- 0.115 to 0.0 +/- 0.0 over the same range: no FS algorithm can
recover the ground-truth support once the local SNR collapses. `AUC_all` stays essentially
flat and near chance (~0.52-0.57) across the whole sweep, since it was always dominated by
the 4995 pure-noise columns regardless of the active-column SNR.

This confirms the data-generating process is now mathematically correct: dataset hardness
under the spiked-covariance track is now driven by the SNR parameter as intended, rather
than being masked by a normalization artifact.
