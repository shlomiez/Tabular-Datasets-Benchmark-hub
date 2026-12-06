# Report 4.0: Dataset Hardening Benchmark (Spiked Covariance + Madelon, Corrected FS-Winner Rule)

Regenerates only two of Report 3's tracks -- Model 1 (Non-Redundant Spiked Covariance) and
Model 2 (Non-Linear Redundancy-Free Madelon) -- under a corrected feature-selector winner
rule: every FS candidate (ANOVA, ExtraTrees, LinearSVC) is scored on every seed
(`evaluate_method_rows_per_selector` in `src/hardening.py`), and the reported winner is
whichever selector has the best `AUC_AFTER_FS` *averaged across seeds*, instead of the
noisier per-seed best-of-three both tracks used independently in Report 3. The old
(uncorrected, global-SNR) spiked-covariance sweep and the XOR / linear-SNR tracks are
intentionally not regenerated here.

## 1. Model 1: Non-Redundant Spiked Covariance (corrected local-SNR sigma, seed-averaged winner)

Source: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/snr_local_fix_4_0/2026-09-15_01-01-59`

Spiked-covariance data, N=200 (100 train / 100 test), P=5000, 5 active features. SNR sweep
extended above the original top (SNR=5) with an SNR=1000 sanity point to verify the fixed
sigma calibration (calibrated on the 5 active/ground-truth columns only, not the full
P=5000 matrix) recovers the ground truth essentially perfectly once the signal totally
dominates the noise: at SNR=1000, Recall_FS=1.000 ± 0.000
and AUC_AFTER_FS=0.973 ± 0.010 (matching AUC_gt=0.973 ± 0.009).

| SNR | AUC_all | FS_Selector | AUC_AFTER_FS | Precision_FS | Recall_FS | AUC_gt |
| --- | --- | --- | --- | --- | --- | --- |
| 1000.000 | 0.577 ± 0.018 | LinearSVC | 0.973 ± 0.010 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.973 ± 0.009 |
| 5.000 | 0.566 ± 0.025 | LinearSVC | 0.891 ± 0.055 | 0.667 ± 0.115 | 0.667 ± 0.115 | 0.921 ± 0.005 |
| 2.000 | 0.550 ± 0.026 | LinearSVC | 0.795 ± 0.101 | 0.600 ± 0.200 | 0.600 ± 0.200 | 0.865 ± 0.019 |
| 1.000 | 0.531 ± 0.037 | LinearSVC | 0.617 ± 0.076 | 0.333 ± 0.231 | 0.333 ± 0.231 | 0.806 ± 0.006 |
| 0.500 | 0.527 ± 0.033 | LinearSVC | 0.537 ± 0.071 | 0.133 ± 0.115 | 0.133 ± 0.115 | 0.732 ± 0.012 |
| 0.100 | 0.520 ± 0.042 | LinearSVC | 0.506 ± 0.096 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.577 ± 0.054 |
| 0.010 | 0.525 ± 0.033 | ExtraTrees | 0.505 ± 0.033 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.513 ± 0.026 |

Figure (docx vers
ion only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/snr_local_fix_4_0/2026-09-15_01-01-59/plots/snr_local_fix_sweep.png`.

With the fix, AUC_gt falls monotonically from 0.921 ± 0.005 at SNR=5
to 0.513 ± 0.026 at SNR=0.01 -- indistinguishable from random
guessing at the lowest SNR. Recall_FS falls from 0.667 ± 0.115 to
0.000 ± 0.000 over the same range. AUC_all stays flat and near chance
(~0.520-0.577) across the whole sweep, since it is
always dominated by the 4995 pure-noise columns regardless of the active-column SNR.

## 2. Model 2: Non-Linear Redundancy-Free Madelon (winning Optuna config reused, seed-averaged winner)

Source: `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/madelon_hardening_4_0/2026-09-15_01-12-05`

Winning configuration reused from Report 3 without re-running Optuna: N=375 (188 pool / 187
test), P=3500 features, n_informative=|GT|=5, class_sep=1.998 (sklearn make_classification,
n_redundant=0, n_repeated=0, hypercube=True, n_clusters_per_class=2 -- the 5 active features
must jointly encode class membership through which hypercube-vertex cluster a sample falls
near, a non-linear multi-feature-synergy structure). Only the hardening/FS run is regenerated,
now on the seed-averaged-winner protocol.

### Sample-selection outcome and GT recovery (mean +/- std)

| Method | N (subset size) | AUC_all | AUC_gt |
| --- | --- | --- | --- |
| Baseline | 187.0 ± 0.0 | 0.762 ± 0.019 | 0.998 ± 0.002 |
| Random Peeling | 62.3 ± 9.5 | 0.627 ± 0.051 | 0.997 ± 0.004 |
| Simulated Annealing | 50.0 ± 0.0 | 0.571 ± 0.016 | 0.998 ± 0.002 |
| Genetic Algorithm | 50.0 ± 0.0 | 0.622 ± 0.015 | 0.999 ± 0.001 |

### FS test: k=|GT|=5 exact-budget FS, seed-averaged winning selector (mean +/- std)

| Method | FS_Selector | AUC_AFTER_FS | Precision_FS | Recall_FS | F1_FS |
| --- | --- | --- | --- | --- | --- |
| Baseline | ExtraTrees | 0.999 ± 0.001 | 0.800 ± 0.000 | 0.800 ± 0.000 | 0.800 ± 0.000 |
| Random Peeling | LinearSVC | 0.991 ± 0.008 | 0.600 ± 0.000 | 0.600 ± 0.000 | 0.600 ± 0.000 |
| Simulated Annealing | LinearSVC | 0.990 ± 0.008 | 0.600 ± 0.000 | 0.600 ± 0.000 | 0.600 ± 0.000 |
| Genetic Algorithm | ExtraTrees | 0.940 ± 0.074 | 0.600 ± 0.000 | 0.600 ± 0.000 | 0.600 ± 0.000 |

Figure (docx version only): `/home/fast/ezrashl1/Tabular-Datasets-Benchmark-hub/output/madelon_hardening_4_0/2026-09-15_01-12-05/plots/madelon_hardening_comparison.png`.

Baseline (no sample-selection hardening) AUC_all is 0.762 ± 0.019
on N=187 pool samples. The hardest sample-selection
method by AUC_all is Simulated Annealing
(AUC_all=0.571 ± 0.016 on
N=50 samples), yet its
AUC_AFTER_FS=0.990 ± 0.008 using the
LinearSVC selector at
Recall_FS=0.600 ± 0.000 -- i.e. selecting down to just the
k=5 FS-chosen columns and refitting recovers most of the baseline's separability even though
the full-feature AUC_all collapsed.

## 3. Why does AUC_AFTER_FS recover after sample-selection hardening drops AUC_all, and how to prevent it

### 3.1 Mechanism

The sample-selection hardening loop (Simulated Annealing / Genetic Algorithm, build_subset_evaluator in src/hardening.py) only ever chooses a *row mask* over the training pool -- it never touches which columns exist or how separable the 5 active columns are. Its cost function is size(w) + hardness_penalty(w) + gt_penalty(w) + size_penalty(w) + balance_penalty(w), where hardness_penalty fires when auc_all (an ExtraTrees fit on *all* P=3500 features) exceeds 0.70, and gt_penalty fires when auc_gt_all (an oracle ExtraTrees fit on the 5 known-active columns only) drops below 0.90. In other words, the optimizer is explicitly rewarded for keeping the oracle's view of the ground truth almost perfectly intact -- it is only asked to defeat a classifier that has to search for the 5 useful columns among 3500.

Row removal can only hurt a classifier by shrinking its training sample; it cannot corrupt the class-conditional distribution of the surviving rows. A 5-dimensional, well-separated classification problem (class_sep=1.998) is sample-efficient: fitting and evaluating it well needs far fewer than 50 rows, which is exactly the floor (min_dataset_size / tau) every hardening method in this benchmark is constrained to stay above. That is why auc_gt_all barely moves -- from baseline's 0.998 ± 0.002 down to only 0.998 ± 0.002 even for Simulated Annealing, the method that pushed auc_all lowest (0.571 ± 0.016, vs. baseline 0.762 ± 0.019). auc_all collapses instead because fewer training rows make the *search* problem -- telling which 5 of 3500 columns matter, inside a depth-3-capped ExtraTrees (fit_etree_auc deliberately underpowers classifiers on wide feature matrices so they cannot just memorize noise correlations) -- much harder, without ever degrading the signal on the 5 columns themselves. Any procedure that manages to isolate those 5 columns -- an oracle, or a real FS selector such as LinearSVC -- recovers nearly all of that intact signal: AUC_AFTER_FS=0.990 ± 0.008 at Recall_FS=0.600 ± 0.000, i.e. even a selector that misses some of the true columns still lands close to the oracle ceiling.

### 3.2 Suggestions for hardening that also defeats AUC_AFTER_FS

1. Stop constraining AUC_gt as a floor; make it (or a real FS-recovered AUC, not the oracle GT-column AUC) part of what is minimized. gt_penalty currently *protects* the ground-truth signal by penalizing the optimizer for letting auc_gt_all fall below 0.90 -- exactly the opposite of what "harden against FS success" requires. Replace it with a term that penalizes auc_after_fs (evaluated the way evaluate_all_fs_candidates already does, over ANOVA/ExtraTrees/LinearSVC) staying high, so the optimizer is rewarded for candidates where the FS-selected subset *also* fails, not just the full-feature fit.
2. Add a signal-level hardening lever, not just a row mask. The spiked-covariance track already demonstrates the lever that actually works: reducing the local SNR on the active columns (generate_spiked_covariance.py's sigma calibrated on the active support) drives AUC_gt and Recall_FS to chance. The Madelon/sample-subset optimizer has no equivalent -- it cannot touch class_sep or inject per-column noise on the 5 active features. Extending the SA/GA decision variable to include a noise-injection or class_sep-shrinkage knob on the active columns (evaluated alongside, or instead of, the row mask) would let hardening directly attack the quantity that FS recovery actually depends on.
3. Treat the auc_all/auc_after_fs gap itself as the thing being minimized. A dataset is only genuinely hardened against FS if both quantities are low *and close together*; the current objective only constrains auc_all and protects auc_gt, so a large gap (as seen here: 0.571 ± 0.016 vs. 0.990 ± 0.008) is not just permitted but effectively guaranteed by construction. Scoring candidates on something like max(auc_all, auc_after_fs) instead of auc_all alone would close that loophole directly.
4. Recognize the limits of a pure sample-selection lever for low-|GT| tracks: with only 5 informative dimensions, no feasible row-count floor is likely to prevent near-ceiling recovery once the right columns are found, since 5-D fits need very few rows. Row-subsetting hardening is better suited to tracks where |GT| (or the effective dimensionality of the signal) is large relative to the sample floor; for small-|GT| tracks like this Madelon configuration, signal-corruption levers (SNR/class_sep/label noise) should be the primary hardening mechanism, with row-subsetting as a secondary, not primary, knob.
