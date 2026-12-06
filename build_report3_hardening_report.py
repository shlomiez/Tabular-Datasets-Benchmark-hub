#!/usr/bin/env python3
"""Build the Report 3 advisor document from the three-track hardening benchmark.

Reuses the docx-building helpers already written for build_snr_madelon_report.py
(_style_document/_add_heading/_add_paragraph/_add_table/_add_picture/_format_value/
_markdown_table/_resolve_run_dir) instead of a special report-3 template -- no such
template exists in this environment (see run_hardening_benchmark.py's sibling scripts
for the underlying data). Produces a fresh output/feature_selection_report_3_final.docx
and matching .md summarizing mean +/- std results per track, per method, under both
FS-budget scenarios (k=50 budget-constrained vs. k=|GT| exact signal matching).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from build_snr_madelon_report import (
    Document,
    Inches,
    Pt,
    RGBColor,
    WD_ALIGN_PARAGRAPH,
    _add_heading,
    _add_paragraph,
    _add_picture,
    _add_table,
    _format_value,
    _markdown_table,
    _resolve_run_dir,
    _style_document,
)
from src.hardening import METHOD_STYLES
from src.utils import ensure_dir

TRACK_ORDER = ["spiked", "xor", "madelon"]
TRACK_TITLES = {
    "spiked": "Track 1: Non-Redundant Spiked Covariance",
    "xor": "Track 2: 5-Way Parity XOR",
    "madelon": "Track 3: Redundancy-Free Madelon",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Report 3 hardening benchmark document.")
    parser.add_argument("--benchmark-output-root", default="output/hardening_benchmark")
    parser.add_argument("--docx-output", default="output/feature_selection_report_3_final.docx")
    parser.add_argument("--markdown-output", default="output/feature_selection_report_3_final.md")
    return parser.parse_args()


def _fmt_mu_sigma(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _method_order(present: list[str]) -> list[str]:
    ordered = [m for m in METHOD_STYLES if m in present]
    ordered += [m for m in present if m not in ordered]
    return ordered


def _core_table(track_df: pd.DataFrame) -> pd.DataFrame:
    scenario_a = track_df.loc[track_df["fs_scenario"] == "k50"].set_index("method")
    methods = _method_order(scenario_a.index.tolist())
    rows = []
    for method in methods:
        row = scenario_a.loc[method]
        rows.append(
            {
                "Method": method,
                "N (subset size)": _fmt_mu_sigma(row["dataset_size_n_mean"], row["dataset_size_n_std"], 1),
                "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "AUC_gt_all": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
                "AUC_gt_info": _fmt_mu_sigma(row["auc_gt_info_mean"], row["auc_gt_info_std"]),
            }
        )
    return pd.DataFrame(rows)


def _scenario_table(track_df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    part = track_df.loc[track_df["fs_scenario"] == scenario].set_index("method")
    methods = _method_order(part.index.tolist())
    rows = []
    for method in methods:
        row = part.loc[method]
        rows.append(
            {
                "Method": method,
                "k": int(row["fs_k_mean"]),
                "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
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
        "# Report 3: Dataset Hardening Benchmark (Three Tracks, Multi-Seed)",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Scope",
        "",
        "Each track runs Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm sample-selection "
        "hardening, aggregated across >=3 seeds (mean +/- std). Feature selection is scored under two budgets: "
        "**Scenario A** (`k=50`, budget-constrained) and **Scenario B** (`k=|GT|`, exact signal matching). "
        "`precision_fs = TP / k`, so Scenario A's precision is mathematically capped at `|GT|/50` regardless of "
        "how well FS recovers the ground truth -- Scenario B removes that ceiling.",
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
            "### Sample-selection outcome and GT recovery",
            "",
            _markdown_table(_core_table(track_df)),
            "",
            "### Scenario A: k=50 (budget-constrained)",
            "",
            _markdown_table(_scenario_table(track_df, "k50")),
            "",
            "### Scenario B: k=|GT| (exact signal matching)",
            "",
            _markdown_table(_scenario_table(track_df, "k_gt")),
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    args = _parse_args()
    run_dir = _resolve_run_dir(Path(args.benchmark_output_root), "hardening_summary_mu_sigma.csv")
    summary = pd.read_csv(run_dir / "hardening_summary_mu_sigma.csv")
    tracks = [t for t in TRACK_ORDER if t in summary["track"].unique()]
    if not tracks:
        raise ValueError(f"No known tracks found in {run_dir / 'hardening_summary_mu_sigma.csv'}")

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(_build_markdown(run_dir, summary, tracks), encoding="utf-8")

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading("Report 3: Dataset Hardening Benchmark", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Three non-redundant synthetic tracks, multi-seed peeling/SA/GA hardening, dual FS-budget comparison"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Scope and FS-budget comparison", 1)
    _add_paragraph(
        document,
        "Each track runs Baseline, Random Peeling, Simulated Annealing, and Genetic Algorithm sample-selection "
        "hardening, aggregated across at least 3 seeds and reported as mean +/- std. Feature selection is scored "
        "under two budgets: Scenario A (k=50, budget-constrained) and Scenario B (k=|GT|, exact signal matching). "
        "Since precision_fs = TP / k, Scenario A's precision is mathematically capped at |GT|/50 no matter how "
        "well FS recovers the true support; Scenario B removes that ceiling and shows the F1 that is achievable "
        "once the FS budget matches the true signal size.",
    )
    _add_paragraph(document, f"Source run directory: {run_dir}")

    for section_index, track in enumerate(tracks, start=2):
        track_df = summary.loc[summary["track"] == track]
        gt_size = _gt_size(track_df)
        _add_heading(document, f"{section_index}. {TRACK_TITLES.get(track, track)}", 1)
        _add_paragraph(
            document,
            f"Ground-truth support size |GT| = {gt_size}. Scenario A precision ceiling = "
            f"{gt_size}/50 = {gt_size / 50:.2f}.",
        )
        _add_table(document, _core_table(track_df), "Sample-selection outcome and GT recovery (mean ± std)")
        _add_table(document, _scenario_table(track_df, "k50"), "Scenario A: k=50 budget-constrained FS (mean ± std)")
        _add_table(document, _scenario_table(track_df, "k_gt"), "Scenario B: k=|GT| exact signal matching FS (mean ± std)")
        plot_path = run_dir / "plots" / f"{track}_fs_scenario_comparison.png"
        if plot_path.exists():
            _add_picture(document, plot_path, f"Figure: {TRACK_TITLES.get(track, track)} -- FS scenario comparison.")

    document.save(str(docx_path))
    print(f"Saved Markdown report: {markdown_path}")
    print(f"Saved DOCX report: {docx_path}")


if __name__ == "__main__":
    main()
