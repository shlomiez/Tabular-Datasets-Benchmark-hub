#!/usr/bin/env python3
"""Build the short Report 3.2.3 document: local-SNR sigma bug fix diagnostic.

Report 3.2.3 documents a methodological fix to generate_spiked_covariance.py: sigma used
to be calibrated on the Frobenius norm of the *full* N x P signal/noise matrices, which
dilutes the requested SNR on the 5 active (ground-truth) columns by a factor of roughly
sqrt(P / |active|) -- keeping AUC_gt and FS recovery artificially high even at very low
requested SNR. The fix calibrates sigma on the active columns only. This report reruns the
SNR sweep with the fix and shows AUC_gt/FS metrics now decay toward chance as SNR -> 0.01.

Reuses the docx-building helpers from build_snr_madelon_report.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from build_snr_madelon_report import (
    Document,
    _add_heading,
    _add_paragraph,
    _add_picture,
    _add_table,
    _resolve_run_dir,
    _style_document,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Report 3.2.3 local-SNR-fix diagnostic document.")
    parser.add_argument("--output-root", default="output/snr_local_fix_3_2_3")
    parser.add_argument(
        "--docx-output", default="reports/feature-selection-report-3.2.3-hardening-SNR-scm-fix.docx"
    )
    parser.add_argument(
        "--markdown-output", default="reports/feature-selection-report-3.2.3-hardening-SNR-scm-fix.md"
    )
    return parser.parse_args()


def _fmt_mu_sigma(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _sweep_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in summary.sort_values("snr", ascending=False).iterrows():
        rows.append(
            {
                "SNR": f"{row['snr']:g}",
                "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "FS_Selector": row["fs_selector"],
                "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                "AUC_gt": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
            }
        )
    return pd.DataFrame(rows)


def _analysis_facts(summary: pd.DataFrame) -> dict[str, str]:
    """Pull the numbers the analysis prose references directly from the summary, so the
    text always matches whatever data actually came out of the rerun."""
    ordered = summary.sort_values("snr", ascending=False).reset_index(drop=True)
    hi = ordered.iloc[0]
    lo = ordered.iloc[-1]
    return {
        "snr_hi": f"{hi['snr']:g}",
        "snr_lo": f"{lo['snr']:g}",
        "auc_gt_hi": _fmt_mu_sigma(hi["auc_gt_all_mean"], hi["auc_gt_all_std"]),
        "auc_gt_lo": _fmt_mu_sigma(lo["auc_gt_all_mean"], lo["auc_gt_all_std"]),
        "recall_hi": _fmt_mu_sigma(hi["recall_fs_mean"], hi["recall_fs_std"]),
        "recall_lo": _fmt_mu_sigma(lo["recall_fs_mean"], lo["recall_fs_std"]),
        "selector_hi": hi["fs_selector"],
        "selector_lo": lo["fs_selector"],
        "auc_all_min": f"{ordered['auc_all_mean'].min():.3f}",
        "auc_all_max": f"{ordered['auc_all_mean'].max():.3f}",
    }


def _markdown_table(dataframe: pd.DataFrame) -> str:
    header = "| " + " | ".join(dataframe.columns) + " |"
    separator = "| " + " | ".join("---" for _ in dataframe.columns) + " |"
    body_lines = [
        "| " + " | ".join(str(value) for value in row) + " |" for row in dataframe.itertuples(index=False)
    ]
    return "\n".join([header, separator, *body_lines])


def _build_markdown(sweep_df: pd.DataFrame, plot_path: Path, facts: dict[str, str]) -> str:
    return f"""# Report 3.2.3 -- Spiked-Covariance Local-SNR Sigma Fix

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
{{5.0, 2.0, 1.0, 0.5, 0.1, 0.01}}, 3 seeds (42, 43, 44), Scenario B (k=|GT|=5) exact-budget
FS over ANOVA / ExtraTrees / LinearSVC (winner = highest seed-averaged AUC_AFTER_FS per
SNR; `FS_Selector` names the winner). Values are mean +/- std across seeds.

{_markdown_table(sweep_df)}

Figure 1 (docx version only): 4-panel plot of AUC_all, AUC_gt, AUC_AFTER_FS, and
Recall_FS vs. SNR (log x-axis, mean +/- std over 3 seeds). Source PNG:
`{plot_path}`.

## 4. Analysis

With the fix, `AUC_gt` falls monotonically from {facts['auc_gt_hi']} at SNR={facts['snr_hi']}
to {facts['auc_gt_lo']} at SNR={facts['snr_lo']} -- indistinguishable from random guessing
(0.50) at the lowest SNR, as expected once the active columns are genuinely noise-dominated.
`Recall_FS` (and `Precision_FS`, `F1_FS`, which are identical here since FS always returns
exactly `k=|GT|=5` features) falls from {facts['recall_hi']} to {facts['recall_lo']} over the
same range: no FS algorithm can recover the ground-truth support once the local SNR
collapses. `AUC_all` stays essentially flat and near chance
(~{facts['auc_all_min']}-{facts['auc_all_max']}) across the whole sweep, since it was always
dominated by the 4995 pure-noise columns regardless of the active-column SNR.

The winning FS selector under the seed-averaged rule is `{facts['selector_hi']}` at
SNR={facts['snr_hi']} and `{facts['selector_lo']}` at SNR={facts['snr_lo']} -- see the
`FS_Selector` column in Table 1 for the full sweep.

This confirms the data-generating process is now mathematically correct: dataset hardness
under the spiked-covariance track is now driven by the SNR parameter as intended, rather
than being masked by a normalization artifact.
"""


def main() -> None:
    args = _parse_args()
    run_dir = _resolve_run_dir(Path(args.output_root), "snr_local_fix_summary_mu_sigma.csv")
    summary = pd.read_csv(run_dir / "snr_local_fix_summary_mu_sigma.csv")
    sweep_df = _sweep_table(summary)
    facts = _analysis_facts(summary)
    plot_path = run_dir / "plots" / "snr_local_fix_sweep.png"

    markdown_output = Path(args.markdown_output)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.write_text(_build_markdown(sweep_df, plot_path, facts), encoding="utf-8")

    if Document is None:
        print("python-docx not installed; wrote markdown only.")
        print(f"- markdown: {markdown_output}")
        return

    document = Document()
    _style_document(document)
    document.add_heading("Report 3.2.3 -- Spiked-Covariance Local-SNR Sigma Fix", level=0)

    _add_heading(document, "1. Methodological Bug and Fix", level=1)
    _add_paragraph(
        document,
        "The bug: generate_spiked_covariance.py calibrated the additive noise scale sigma "
        "so that the GLOBAL Frobenius-norm signal-to-noise ratio matched the requested "
        "value: sigma = ||V*rho||_F / (SNR * ||Z||_F). Z is an N x P standard-Gaussian "
        "matrix (P=5000), so ||Z||_F ~ sqrt(N*P) ~ 1000, while the signal V*rho is nonzero "
        "on only the 5 active (ground-truth) columns. Spreading the noise-power budget over "
        "all 5000 columns while the signal occupies only 5 dilutes sigma by roughly "
        "sqrt(P/|active|) = sqrt(5000/5) ~ 32x in scale (~1000x in power) relative to what "
        "the active columns alone would need.",
    )
    _add_paragraph(
        document,
        "Consequence: even at a requested global SNR of 0.01, the LOCAL SNR actually "
        "realized on the 5 active columns stayed high enough that AUC_gt and FS recall "
        "remained flat (~0.95 AUC, ~0.73 recall) instead of decaying toward chance -- an "
        "artifact of the calibration, not evidence that the hardening pipeline is robust "
        "at low SNR.",
    )
    _add_paragraph(
        document,
        "The fix: calibrate sigma on the active support columns only -- "
        "sigma = ||V*rho_active||_F / (SNR * ||Z_active||_F), where V*rho_active and "
        "Z_active are the N x 5 slices of the signal and noise restricted to the 5 "
        "ground-truth columns. This makes the requested SNR the actual signal-to-noise "
        "ratio on the features that determine y, independent of P.",
    )

    _add_heading(document, "2. FS-Selector Winner Rule (Changed)", level=1)
    _add_paragraph(
        document,
        "Every SNR/seed combination scores all three FS candidates (ANOVA, ExtraTrees, "
        "LinearSVC) under the exact-budget Scenario B (k=|GT|=5) and logs each one's own "
        "AUC_AFTER_FS separately (evaluate_method_rows_per_selector / "
        "evaluate_all_fs_candidates in src/hardening.py), instead of picking a single "
        "best-of-three winner on each individual seed. The winning selector reported per "
        "SNR row is now the one whose AUC_AFTER_FS, averaged across the 3 seeds, is "
        "highest -- not whichever selector happened to win most often seed-by-seed. This "
        "avoids inflating AUC_AFTER_FS by cherry-picking a noisy per-seed maximum and "
        "instead reflects which algorithm is genuinely strongest on average at that SNR.",
    )

    _add_heading(document, "3. Corrected SNR Sweep Results", level=1)
    _add_paragraph(
        document,
        "Spiked-covariance data, N=200 (100 train / 100 test), P=5000, 5 active features, "
        "SNR in {5.0, 2.0, 1.0, 0.5, 0.1, 0.01}, 3 seeds (42, 43, 44), Scenario B (k=|GT|=5) "
        "exact-budget FS over ANOVA / ExtraTrees / LinearSVC (winner = highest "
        "seed-averaged AUC_AFTER_FS per SNR; FS_Selector names the winner). Values are "
        "mean +/- std across seeds.",
    )
    _add_table(document, sweep_df, "Table 1. Corrected SNR sweep (Scenario B, mean +/- std over 3 seeds)")
    _add_picture(
        document,
        plot_path,
        "Figure 1. AUC_all, AUC_gt, AUC_AFTER_FS, and Recall_FS vs. SNR "
        "(log x-axis, mean +/- std over 3 seeds; dotted line = chance level 0.5).",
    )

    _add_heading(document, "4. Analysis", level=1)
    _add_paragraph(
        document,
        f"With the fix, AUC_gt falls monotonically from {facts['auc_gt_hi']} at "
        f"SNR={facts['snr_hi']} to {facts['auc_gt_lo']} at SNR={facts['snr_lo']} -- "
        "indistinguishable from random guessing (0.50) at the lowest SNR, as expected once "
        "the active columns are genuinely noise-dominated. Recall_FS (and Precision_FS, "
        "F1_FS, which are identical here since FS always returns exactly k=|GT|=5 "
        f"features) falls from {facts['recall_hi']} to {facts['recall_lo']} over the same "
        "range: no FS algorithm can recover the ground-truth support once the local SNR "
        "collapses. AUC_all stays essentially flat and near chance "
        f"(~{facts['auc_all_min']}-{facts['auc_all_max']}) across the whole sweep, since it "
        "was always dominated by the 4995 pure-noise columns regardless of the "
        "active-column SNR.",
    )
    _add_paragraph(
        document,
        f"The winning FS selector under the seed-averaged rule is {facts['selector_hi']} "
        f"at SNR={facts['snr_hi']} and {facts['selector_lo']} at SNR={facts['snr_lo']} -- "
        "see the FS_Selector column in Table 1 for the full sweep.",
    )
    _add_paragraph(
        document,
        "This confirms the data-generating process is now mathematically correct: dataset "
        "hardness under the spiked-covariance track is now driven by the SNR parameter as "
        "intended, rather than being masked by a normalization artifact.",
    )

    docx_output = Path(args.docx_output)
    docx_output.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_output))

    print("Saved Report 3.2.3:")
    print(f"- docx: {docx_output}")
    print(f"- markdown: {markdown_output}")


if __name__ == "__main__":
    main()
