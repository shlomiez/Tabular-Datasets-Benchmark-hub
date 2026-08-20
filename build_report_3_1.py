#!/usr/bin/env python3
"""Build the Report 3.1 advisor document from the linear-SNR / XOR-dimensionality FS benchmark.

Reuses the docx-building helpers already written for build_snr_madelon_report.py
(_style_document/_add_heading/_add_paragraph/_add_table/_add_picture/_format_value/
_markdown_table/_resolve_run_dir) -- no blank-table template exists in this environment
(the two existing reports/generating_hard_dataset_report_*.docx files are already-populated
narrative theses, not templates). Produces a fresh, fully-populated
reports/feature-selection-report-3.1-final.docx and matching .md summarizing mean +/- std
results per track, per FS selector (ANOVA/ExtraTrees/LinearSVC), under both FS-budget
scenarios (k=50 budget-constrained vs. k=|GT|=5 exact signal matching).
"""

from __future__ import annotations

import argparse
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

TRACK_ORDER = ["snr", "xor"]
TRACK_TITLES = {
    "snr": "Track 1: Linear Model SNR Sweep",
    "xor": "Track 2: Binary XOR Dimensionality Sweep",
}
SWEEP_LABEL = {"snr": "SNR", "xor": "P (features)"}
FS_SELECTOR_ORDER = ["ANOVA", "ExtraTrees", "LinearSVC"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Report 3.1 linear-SNR / XOR-dimensionality FS benchmark document.")
    parser.add_argument("--benchmark-output-root", default="output/report_3_1_benchmark")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-3.1-final.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-3.1-final.md")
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


def _scenario_table(track_df: pd.DataFrame, track: str, scenario: str) -> pd.DataFrame:
    part = track_df.loc[track_df["fs_scenario"] == scenario].copy()
    part = part.sort_values(["sweep_value", "fs_selector"])
    selectors = _selector_order(part["fs_selector"].unique().tolist())
    sweep_label = SWEEP_LABEL[track]

    rows = []
    for sweep_value in sorted(part["sweep_value"].unique()):
        for selector in selectors:
            row = part.loc[(part["sweep_value"] == sweep_value) & (part["fs_selector"] == selector)]
            if row.empty:
                continue
            row = row.iloc[0]
            rows.append(
                {
                    sweep_label: (f"{sweep_value:g}" if track == "snr" else int(sweep_value)),
                    "FS Selector": selector,
                    "k": int(row["fs_k_mean"]),
                    "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                    "AUC_gt": _fmt_mu_sigma(row["auc_gt_mean"], row["auc_gt_std"]),
                    "AUC_after_FS": _fmt_mu_sigma(row["auc_fs_mean"], row["auc_fs_std"]),
                    "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                    "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                    "F1_FS": _fmt_mu_sigma(row["f1_fs_mean"], row["f1_fs_std"]),
                }
            )
    return pd.DataFrame(rows)


def _gt_size(track_df: pd.DataFrame) -> int:
    return int(track_df.loc[track_df["fs_scenario"] == "k_gt", "fs_k_mean"].iloc[0])


def _build_markdown(run_dir: Path, summary: pd.DataFrame, tracks: list[str]) -> str:
    lines = [
        "# Report 3.1: Linear-SNR & XOR-Dimensionality Feature Selection Benchmark",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Scope",
        "",
        "Direct FS-recovery evaluation (no sample-selection hardening) on a fixed N=200 "
        "(100 train / 100 test, exactly 50/50 class-balanced whenever the label supports it) split, "
        "across three FS algorithms (ANOVA, ExtraTrees, LinearSVC), aggregated across >=3 seeds "
        "(42, 43, 44) as mean +/- std. Each track sweeps its own difficulty knob (SNR for Track 1, "
        "feature dimensionality P for Track 2) and is scored under two feature budgets: "
        "**Scenario A** (`k=50`, budget-constrained) and **Scenario B** (`k=5`, exact signal matching, "
        "`k == |GT|`). Since `precision_fs = TP / k`, Scenario A's precision is mathematically capped "
        "at `5/50 = 0.10` no matter how well FS recovers the true 5-feature support -- Scenario B "
        "removes that ceiling.",
        "",
    ]
    for track in tracks:
        track_df = summary.loc[summary["track"] == track]
        gt_size = _gt_size(track_df)
        lines += [
            f"## {TRACK_TITLES.get(track, track)}",
            "",
            f"Ground-truth support size `|GT| = {gt_size}` -> Scenario A precision ceiling = "
            f"`{gt_size}/50 = {gt_size / 50:.2f}`.",
            "",
            "### Scenario A: k=50 (budget-constrained)",
            "",
            _markdown_table(_scenario_table(track_df, track, "k50")),
            "",
            "### Scenario B: k=|GT| (exact signal matching)",
            "",
            _markdown_table(_scenario_table(track_df, track, "k_gt")),
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    args = _parse_args()
    run_dir = _resolve_run_dir(Path(args.benchmark_output_root), "report_3_1_summary_mu_sigma.csv")
    summary = pd.read_csv(run_dir / "report_3_1_summary_mu_sigma.csv")
    tracks = [t for t in TRACK_ORDER if t in summary["track"].unique()]
    if not tracks:
        raise ValueError(f"No known tracks found in {run_dir / 'report_3_1_summary_mu_sigma.csv'}")

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(_build_markdown(run_dir, summary, tracks), encoding="utf-8")

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading("Report 3.1: Linear-SNR & XOR-Dimensionality FS Benchmark", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Two clean synthetic tracks, direct multi-seed FS-recovery evaluation, dual FS-budget comparison"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Scope and FS-budget comparison", 1)
    _add_paragraph(
        document,
        "Both tracks fix N=200 with a strict 100 train / 100 test split (exactly 50/50 class-balanced "
        "whenever the label supports it), evaluated with three standard FS algorithms (ANOVA, "
        "ExtraTrees, LinearSVC) across at least 3 seeds, reported as mean +/- std. Feature selection is "
        "scored under two budgets: Scenario A (k=50, budget-constrained) and Scenario B (k=5, exact "
        "signal matching, since |GT|=5 in both tracks). Since precision_fs = TP / k, Scenario A's "
        "precision is mathematically capped at 5/50=0.10 no matter how well FS recovers the true "
        "support; Scenario B removes that ceiling and shows the F1 achievable once the FS budget "
        "matches the true signal size.",
    )
    _add_paragraph(
        document,
        "Note (Track 2 only): when the swept feature dimensionality P is below the k=50 budget "
        "(P=10, 20, 40), the FS selector is capped at k=min(50, P) -- i.e. it selects every available "
        "feature -- so precision at those points equals |GT|/P by construction rather than reflecting "
        "genuine FS discrimination. The 'k' column in the Scenario A tables below shows the actual "
        "(possibly clamped) k used at each P.",
    )
    _add_paragraph(document, f"Source run directory: {run_dir}")

    for section_index, track in enumerate(tracks, start=2):
        track_df = summary.loc[summary["track"] == track]
        gt_size = _gt_size(track_df)
        _add_heading(document, f"{section_index}. {TRACK_TITLES.get(track, track)}", 1)
        _add_paragraph(
            document,
            f"Ground-truth support size |GT| = {gt_size}. Scenario A precision ceiling = "
            f"{gt_size}/50 = {gt_size / 50:.2f}. auc_all is an ExtraTrees baseline trained on all "
            f"features (no FS); auc_gt is an oracle ExtraTrees trained strictly on the true {gt_size} "
            f"active features.",
        )
        _add_table(document, _scenario_table(track_df, track, "k50"), "Scenario A: k=50 budget-constrained FS (mean ± std)")
        _add_table(document, _scenario_table(track_df, track, "k_gt"), "Scenario B: k=|GT| exact signal matching FS (mean ± std)")
        plot_path = run_dir / "plots" / f"{track}_fs_recovery_vs_difficulty.png"
        if plot_path.exists():
            _add_picture(document, plot_path, f"Figure: {TRACK_TITLES.get(track, track)} -- FS recovery vs. difficulty knob.")

    document.save(str(docx_path))
    print(f"Saved Markdown report: {markdown_path}")
    print(f"Saved DOCX report: {docx_path}")


if __name__ == "__main__":
    main()
