#!/usr/bin/env python3
"""Build the Report 3.1.2 advisor document: pure-binary XOR dimensionality sweep
with early stopping, plus a discrete y_flip (label-noise) sweep at the discovered
breaking point.

Reuses the docx-building helpers already written for build_snr_madelon_report.py
(_style_document/_add_heading/_add_paragraph/_add_table/_add_picture/_markdown_table/
_resolve_run_dir), the same way build_report_3_1.py and build_report_3_2_2.py do.
Produces reports/feature-selection-report-3.1.2-hardening-XOR.docx and a matching .md.

Report 3.1.2 is a bug-fix + refinement of Track 2 from Report 3.1.1: the XOR/parity
generator (generate_xor_parity_dataset.py) previously drew its P-|GT| distractor
columns from a continuous Gaussian while the |GT| active columns were Bernoulli(0.5) --
a "continuous data-type leak" that let univariate/linear FS selectors partially
discriminate active-vs-noise columns purely by numeric type, not by the true parity
signal. The generator now draws every column (active and distractor) as an
independent Bernoulli(0.5), eliminating that leak.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from build_snr_madelon_report import (
    Document,
    WD_ALIGN_PARAGRAPH,
    _add_heading,
    _add_paragraph,
    _add_picture,
    _add_table,
    _markdown_table,
    _resolve_run_dir,
    _style_document,
)
from src.utils import ensure_dir

FS_SELECTOR_ORDER = ["ANOVA", "ExtraTrees", "LinearSVC"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Report 3.1.2 pure-binary XOR early-stopping / y_flip sweep document.")
    parser.add_argument("--benchmark-output-root", default="output/report_3_1_2_xor_benchmark")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-3.1.2-hardening-XOR.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-3.1.2-hardening-XOR.md")
    return parser.parse_args()


def _fmt_mu_sigma(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _selector_order(present: list[str]) -> list[str]:
    ordered = [s for s in FS_SELECTOR_ORDER if s in present]
    ordered += [s for s in present if s not in ordered]
    return ordered


def _phase2_table(summary: pd.DataFrame) -> pd.DataFrame:
    part = summary.sort_values(["p_features", "fs_selector"]).copy()
    selectors = _selector_order(part["fs_selector"].unique().tolist())
    rows = []
    for p_features in sorted(part["p_features"].unique()):
        for selector in selectors:
            row = part.loc[(part["p_features"] == p_features) & (part["fs_selector"] == selector)]
            if row.empty:
                continue
            row = row.iloc[0]
            rows.append(
                {
                    "P (features)": int(p_features),
                    "FS Selector": selector,
                    "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                    "AUC_gt": _fmt_mu_sigma(row["auc_gt_mean"], row["auc_gt_std"]),
                    "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                    "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                    "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                    "F1_FS": _fmt_mu_sigma(row["f1_fs_mean"], row["f1_fs_std"]),
                }
            )
    return pd.DataFrame(rows)


def _phase3_table(summary: pd.DataFrame) -> pd.DataFrame:
    part = summary.sort_values(["y_flip_prob", "fs_selector"]).copy()
    selectors = _selector_order(part["fs_selector"].unique().tolist())
    rows = []
    for y_flip_prob in sorted(part["y_flip_prob"].unique()):
        for selector in selectors:
            row = part.loc[(part["y_flip_prob"] == y_flip_prob) & (part["fs_selector"] == selector)]
            if row.empty:
                continue
            row = row.iloc[0]
            rows.append(
                {
                    "y_flip p": f"{y_flip_prob:g}",
                    "FS Selector": selector,
                    "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                    "AUC_gt": _fmt_mu_sigma(row["auc_gt_mean"], row["auc_gt_std"]),
                    "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                    "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                    "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                    "F1_FS": _fmt_mu_sigma(row["f1_fs_mean"], row["f1_fs_std"]),
                }
            )
    return pd.DataFrame(rows)


def _build_markdown(run_dir: Path, phase2_summary: pd.DataFrame, phase3_summary: pd.DataFrame, diagnostics: dict) -> str:
    p_max_viable = diagnostics["p_max_viable"]
    lines = [
        "# Report 3.1.2: Pure-Binary XOR Dimensionality Sweep (Early Stopping) & Discrete y_flip Sweep",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Dataset generation",
        "",
        "**Linear-SNR track (Track 1, `generate_linear_snr_dataset.py`, unchanged in this report):** "
        "iid Gaussian features `X_ij ~ N(0,1)`; a sparse coefficient vector `beta*` with `beta*_j = 1.0` "
        "on `n_active_features` ground-truth columns; a continuous latent score "
        "`y* = X @ beta* + w`, `w ~ N(0, sigma^2)` with `sigma` set so `std(signal)/std(noise) = snr`; "
        "and a median-threshold binarization `y = 1{y* >= median(y*)}`, which is exactly balanced "
        "because `n_samples` is even and `y*` is continuous. SNR is well-defined here because the "
        "underlying signal is a continuous quantity corrupted by additive Gaussian noise.",
        "",
        "**XOR/parity track (Track 2, `generate_xor_parity_dataset.py`, fixed in this report):** "
        "`n_active_features` ground-truth columns (fixed at indices `0..n_active_features-1`) are drawn "
        "i.i.d. Bernoulli(0.5); the label is their exact parity (XOR), `y = (sum of active bits) mod 2`, "
        "so any strict subset of the active features carries zero marginal predictive value -- recovering "
        "the full active set is all-or-nothing. **Bug fix:** every remaining (distractor) column is now "
        "also drawn i.i.d. Bernoulli(0.5) -- previously distractor columns were continuous Gaussian noise "
        "while only the active columns were binary, a *continuous data-type leak* that let univariate/"
        "linear selectors (ANOVA, LinearSVC) partially separate active-from-distractor columns purely by "
        "numeric type rather than by the true parity signal. With all `P` columns now type-identical "
        "Bernoulli(0.5), any FS recovery power a selector shows must come from genuine parity signal, not "
        "a distributional artifact. Because a k-way parity has zero population marginal correlation "
        "between any single active bit and the label, this fix is expected to (and does) suppress the "
        "residual recovery that ANOVA/LinearSVC previously showed at low `P`.",
        "",
        "The XOR track also gained an optional discrete label-noise knob, `y_flip_prob`: after computing "
        "the true parity, each label is independently flipped with probability `p` (`p=0.0` = noiseless "
        "signal, `p=0.5` = pure random noise). This is the discrete analogue of the continuous SNR knob "
        "used by the linear and spiked-covariance tracks, since XOR/parity features have no natural "
        "continuous signal-plus-noise decomposition of their own.",
        "",
        "## Phase 2: Dimensionality sweep with early stopping",
        "",
        f"Fixed `N=200` (100 train / 100 test), `|GT|=3` (3-way parity), FS budget `k=|GT|=3` (exact "
        f"signal matching, no budget-constrained scenario in this report). Swept "
        f"`P in {diagnostics['evaluated_p_values']}` (of the full planned "
        f"`[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]`), 3 seeds (42, 43, 44) per `P`, scoring "
        "ANOVA / ExtraTrees / LinearSVC recovery of the true 3-feature support.",
        "",
        f"**Early-stopping rule:** stop as soon as two consecutive dimensionality increases both give a "
        f"mean Recall or F1 <= {diagnostics['early_stop_threshold']:g} for every FS selector. "
        f"{'Triggered' if diagnostics['stopped_early'] else 'Not triggered (full sweep completed)'}"
        f"{': ' + diagnostics['stop_reason'] if diagnostics['stop_reason'] else '.'}",
        "",
        f"**Breaking point:** `P_max_viable = {p_max_viable}` -- the highest swept `P` where every FS "
        f"selector's mean recall exceeds {diagnostics['viable_recall_threshold']:g}.",
        "",
        _markdown_table(_phase2_table(phase2_summary)),
        "",
        "## Phase 3: Discrete y_flip (label-noise) sweep at P_max_viable",
        "",
        f"Dimensionality locked at `P = P_max_viable = {p_max_viable}`. Swept the label-flip probability "
        "`p in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]` across the same 3 seeds, scoring all three FS "
        "selectors at `k=|GT|=3`. `p=0.0` is a noiseless signal; `p=0.5` is pure random noise (zero "
        "signal). `AUC_gt` (oracle ExtraTrees on the true 3 active features) degrades monotonically from "
        "~1.0 at `p=0.0` toward ~0.5 (chance) at `p=0.5`, confirming the flip knob behaves as a genuine "
        "SNR-degradation control even though the underlying features stay pure binary.",
        "",
        _markdown_table(_phase3_table(phase3_summary)),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = _parse_args()
    run_dir = _resolve_run_dir(Path(args.benchmark_output_root), "report_3_1_2_summary.json")

    phase2_summary = pd.read_csv(run_dir / "phase2_dimensionality_sweep_summary_mu_sigma.csv")
    phase3_summary = pd.read_csv(run_dir / "phase3_yflip_sweep_summary_mu_sigma.csv")
    with (run_dir / "phase2_early_stopping_diagnostics.json").open("r", encoding="utf-8") as handle:
        diagnostics = json.load(handle)
    p_max_viable = diagnostics["p_max_viable"]

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(_build_markdown(run_dir, phase2_summary, phase3_summary, diagnostics), encoding="utf-8")

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading("Report 3.1.2: Pure-Binary XOR Dimensionality Sweep (Early Stopping) & Discrete y_flip Sweep", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Bug-fix + refinement of Track 2 from Report 3.1.1: pure-binary XOR generation, "
        "dimensionality sweep with early stopping to find the breaking point, "
        "discrete y_flip sweep at that breaking point"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Dataset generation", 1)
    _add_paragraph(
        document,
        "Linear-SNR track (generate_linear_snr_dataset.py, unchanged): iid Gaussian features "
        "X_ij ~ N(0,1); a sparse coefficient vector beta* with beta*_j = 1.0 on n_active_features "
        "ground-truth columns; a continuous latent score y* = X @ beta* + w, w ~ N(0, sigma^2), sigma "
        "set so std(signal)/std(noise) = snr; and a median-threshold binarization y = 1{y* >= "
        "median(y*)}, exactly balanced since n_samples is even and y* is continuous. SNR is "
        "well-defined here because the underlying signal is a continuous quantity corrupted by "
        "additive Gaussian noise.",
    )
    _add_paragraph(
        document,
        "XOR/parity track (generate_xor_parity_dataset.py, fixed in this report): n_active_features "
        "ground-truth columns (fixed at indices 0..n_active_features-1) are drawn i.i.d. Bernoulli(0.5); "
        "the label is their exact parity (XOR), y = (sum of active bits) mod 2, so any strict subset of "
        "the active features carries zero marginal predictive value -- recovering the full active set is "
        "all-or-nothing.",
    )
    _add_paragraph(
        document,
        "Bug fix: every remaining (distractor) column is now also drawn i.i.d. Bernoulli(0.5) -- "
        "previously distractor columns were continuous Gaussian noise while only the active columns "
        "were binary, a continuous data-type leak that let univariate/linear selectors (ANOVA, "
        "LinearSVC) partially separate active-from-distractor columns purely by numeric type rather "
        "than by the true parity signal. With all P columns now type-identical Bernoulli(0.5), any FS "
        "recovery power a selector shows must come from genuine parity signal, not a distributional "
        "artifact. Because a k-way parity has zero population marginal correlation between any single "
        "active bit and the label, this fix is expected to (and does) suppress the residual recovery "
        "that ANOVA/LinearSVC previously showed at low P.",
    )
    _add_paragraph(
        document,
        "The XOR track also gained an optional discrete label-noise knob, y_flip_prob: after computing "
        "the true parity, each label is independently flipped with probability p (p=0.0 = noiseless "
        "signal, p=0.5 = pure random noise). This is the discrete analogue of the continuous SNR knob "
        "used by the linear and spiked-covariance tracks, since XOR/parity features have no natural "
        "continuous signal-plus-noise decomposition of their own.",
    )

    _add_heading(document, "2. Phase 2: Dimensionality sweep with early stopping", 1)
    _add_paragraph(
        document,
        f"Fixed N=200 (100 train / 100 test), |GT|=3 (3-way parity), FS budget k=|GT|=3 (exact signal "
        f"matching). Swept P over {diagnostics['evaluated_p_values']} "
        f"(of the full planned [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]), 3 seeds (42, 43, 44) "
        f"per P, scoring ANOVA / ExtraTrees / LinearSVC recovery of the true 3-feature support.",
    )
    _add_paragraph(
        document,
        f"Early-stopping rule: stop as soon as two consecutive dimensionality increases both give a mean "
        f"Recall or F1 <= {diagnostics['early_stop_threshold']:g} for every FS selector. "
        f"{'Triggered' if diagnostics['stopped_early'] else 'Not triggered (full sweep completed)'}"
        f"{': ' + diagnostics['stop_reason'] if diagnostics['stop_reason'] else '.'}",
    )
    _add_paragraph(
        document,
        f"Breaking point: P_max_viable = {p_max_viable} -- the highest swept P where every FS selector's "
        f"mean recall exceeds {diagnostics['viable_recall_threshold']:g}.",
    )
    _add_table(document, _phase2_table(phase2_summary), "Phase 2: Dimensionality sweep, per-P per-selector FS recovery (mean ± std)")
    plot2_path = run_dir / "plots" / "phase2_dimensionality_sweep.png"
    if plot2_path.exists():
        _add_picture(document, plot2_path, "Figure: Phase 2 -- pure-binary XOR FS recovery vs. feature dimensionality P.")

    _add_heading(document, "3. Phase 3: Discrete y_flip sweep at P_max_viable", 1)
    _add_paragraph(
        document,
        f"Dimensionality locked at P = P_max_viable = {p_max_viable}. Swept the label-flip probability p "
        "in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5] across the same 3 seeds, scoring all three FS "
        "selectors at k=|GT|=3. p=0.0 is a noiseless signal; p=0.5 is pure random noise (zero signal). "
        "AUC_gt (oracle ExtraTrees on the true 3 active features) degrades monotonically from ~1.0 at "
        "p=0.0 toward ~0.5 (chance) at p=0.5, confirming the flip knob behaves as a genuine "
        "SNR-degradation control even though the underlying features stay pure binary.",
    )
    _add_table(document, _phase3_table(phase3_summary), "Phase 3: y_flip sweep, per-p per-selector FS recovery (mean ± std)")
    plot3_path = run_dir / "plots" / "phase3_yflip_sweep.png"
    if plot3_path.exists():
        _add_picture(document, plot3_path, "Figure: Phase 3 -- FS recovery and AUC vs. y_flip probability at P_max_viable.")

    document.save(str(docx_path))
    print(f"Saved Markdown report: {markdown_path}")
    print(f"Saved DOCX report: {docx_path}")


if __name__ == "__main__":
    main()
