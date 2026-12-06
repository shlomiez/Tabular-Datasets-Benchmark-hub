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

## 2. FS-Selector Winner Rule (Changed)

Every SNR/seed combination scores all three FS candidates (ANOVA, ExtraTrees, LinearSVC)
under the exact-budget Scenario B (`k=|GT|=5`) and logs each one's own `AUC_AFTER_FS`
separately (`evaluate_method_rows_per_selector` / `evaluate_all_fs_candidates` in
`src/hardening.py`), instead of picking a single best-of-three winner on each individual
seed. The winning selector reported per SNR row is now the one whose `AUC_AFTER_FS`,
*averaged across the 3 seeds*, is highest -- not whichever selector happened to win most
often seed-by-seed. This avoids inflating `AUC_AFTER_FS` by cherry-picking a noisy per-seed
maximum and instead reflects which algorithm is genuinely strongest on average at that SNR.

## 3. Corrected SNR Sweep Results

Spiked-covariance data, N=200 (100 train / 100 test), P=5000, 5 active features, SNR in
{5.0, 2.0, 1.0, 0.5, 0.1, 0.01}, 3 seeds (42, 43, 44), Scenario B (k=|GT|=5) exact-budget
FS over ANOVA / ExtraTrees / LinearSVC (winner = highest seed-averaged AUC_AFTER_FS per
SNR; `FS_Selector` names the winner). Values are mean +/- std across seeds.

| SNR | AUC_all | FS_Selector | AUC_AFTER_FS | Precision_FS | Recall_FS | AUC_gt |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.566 ± 0.025 | LinearSVC | 0.891 ± 0.055 | 0.667 ± 0.115 | 0.667 ± 0.115 | 0.921 ± 0.005 |
| 2 | 0.550 ± 0.026 | LinearSVC | 0.795 ± 0.101 | 0.600 ± 0.200 | 0.600 ± 0.200 | 0.865 ± 0.019 |
| 1 | 0.531 ± 0.037 | LinearSVC | 0.617 ± 0.076 | 0.333 ± 0.231 | 0.333 ± 0.231 | 0.806 ± 0.006 |
| 0.5 | 0.527 ± 0.033 | LinearSVC | 0.537 ± 0.071 | 0.133 ± 0.115 | 0.133 ± 0.115 | 0.732 ± 0.012 |
| 0.1 | 0.520 ± 0.042 | LinearSVC | 0.506 ± 0.096 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.577 ± 0.054 |
| 0.01 | 0.525 ± 0.033 | ExtraTrees | 0.505 ± 0.033 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.513 ± 0.026 |

Figure 1 (docx version only): 4-panel plot of AUC_all, AUC_gt, AUC_AFTER_FS, and
Recall_FS vs. SNR (log x-axis, mean +/- std over 3 seeds). Source PNG:
`/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/snr_local_fix_3_2_3/2026-09-11_00-02-27/plots/snr_local_fix_sweep.png`.

## 4. Analysis

With the fix, `AUC_gt` falls monotonically from 0.921 ± 0.005 at SNR=5
to 0.513 ± 0.026 at SNR=0.01 -- indistinguishable from random guessing
(0.50) at the lowest SNR, as expected once the active columns are genuinely noise-dominated.
`Recall_FS` (and `Precision_FS`, `F1_FS`, which are identical here since FS always returns
exactly `k=|GT|=5` features) falls from 0.667 ± 0.115 to 0.000 ± 0.000 over the
same range: no FS algorithm can recover the ground-truth support once the local SNR
collapses. `AUC_all` stays essentially flat and near chance
(~0.520-0.566) across the whole sweep, since it was always
dominated by the 4995 pure-noise columns regardless of the active-column SNR.

The winning FS selector under the seed-averaged rule is `LinearSVC` at
SNR=5 and `ExtraTrees` at SNR=0.01 -- see the
`FS_Selector` column in Table 1 for the full sweep.

This confirms the data-generating process is now mathematically correct: dataset hardness
under the spiked-covariance track is now driven by the SNR parameter as intended, rather
than being masked by a normalization artifact.
