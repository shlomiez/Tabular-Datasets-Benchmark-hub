#!/usr/bin/env python3
"""Build a concise advisor report for the SNR and Madelon experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dir

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor
except ImportError:
    Document = None
    WD_ALIGN_PARAGRAPH = None
    Inches = None
    Pt = None
    RGBColor = None

BLUE = (31, 78, 121)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the advisor-facing SNR and Madelon progress report.")
    parser.add_argument("--snr-output-root", default="output/snr_impact_experiment")
    parser.add_argument("--madelon-output-root", default="output/madelon_hardening_experiment")
    parser.add_argument("--easiness-output-root", default="output/madelon_easiness_experiment")
    parser.add_argument("--docx-output", default="output/advisor_progress_report_snr_madelon.docx")
    parser.add_argument("--markdown-output", default="output/advisor_progress_report_snr_madelon.md")
    return parser.parse_args()


def _resolve_run_dir(output_root: Path, expected_file: str) -> Path:
    output_root = output_root.expanduser().resolve()
    if (output_root / expected_file).exists():
        return output_root
    candidates = sorted(
        path for path in output_root.iterdir() if path.is_dir() and (path / expected_file).exists()
    )
    if not candidates:
        raise FileNotFoundError(f"Could not find {expected_file} under {output_root}")
    return candidates[-1]


def _format_value(value: Any, digits: int = 3) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _markdown_table(dataframe: pd.DataFrame) -> str:
    headers = list(dataframe.columns)
    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in dataframe.itertuples(index=False):
        rows.append("| " + " | ".join(_format_value(value) for value in row) + " |")
    return "\n".join(rows)


def _snr_summary_table(snr: pd.DataFrame) -> pd.DataFrame:
    return (
        snr.groupby("method", as_index=False)
        .agg(
            mean_auc_all=("auc_all", "mean"),
            mean_auc_fs=("auc_fs", "mean"),
            mean_auc_gt=("auc_gt", "mean"),
            mean_retained_n=("dataset_size_n", "mean"),
        )
        .sort_values("mean_auc_all")
        .reset_index(drop=True)
    )


def _snr_per_level_table(snr: pd.DataFrame) -> pd.DataFrame:
    table = snr.pivot_table(index="snr", columns="method", values="auc_all", aggfunc="mean")
    return table.sort_index(ascending=False).reset_index().rename_axis(None, axis=1)


def _madelon_baseline_table(easiness: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "scenario",
        "n_samples",
        "n_features",
        "n_informative",
        "n_redundant",
        "n_repeated",
        "auc_all",
        "auc_fs",
        "auc_gt_all",
    ]
    return easiness.loc[easiness["method"] == "Baseline", columns].copy()


def _madelon_recommended_table(easiness: pd.DataFrame) -> pd.DataFrame:
    rows = easiness[
        (easiness["n_samples"] == 500)
        & (easiness["n_features"] == 2000)
        & (easiness["n_informative"] == 15)
    ]
    return rows[
        ["method", "dataset_size_n", "auc_all", "auc_fs", "auc_gt_info", "auc_gt_all", "redundancy_gap"]
    ].copy()


def _build_markdown(
    snr_dir: Path,
    madelon_dir: Path,
    easiness_dir: Path,
    snr: pd.DataFrame,
    madelon: pd.DataFrame,
    easiness: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "# Thesis Progress Update: SNR and Madelon Feature-Selection Experiments",
            "",
            "## Scope and theory",
            "",
            "This update evaluates two controlled synthetic settings for feature-selection benchmarking. "
            "AUC is the ranking probability of a positive sample above a negative sample; 0.5 is chance.",
            "",
            "For the spiked-covariance data, `SNR = signal energy / noise energy`. Lower SNR reduces the "
            "distinguishability of signal and therefore should lower all-feature performance. For Madelon-like "
            "data, informative variables determine the label, redundant and repeated variables duplicate parts "
            "of that information, and the remaining variables are noise. `AUC_all` measures difficulty in the "
            "full space, whereas `AUC_FS` measures recoverable performance after feature selection.",
            "",
            "## Experimental design",
            "",
            "- SNR sweep: 200 samples, 5,000 features, 50 active features, SNR in "
            "`{2.0, 1.5, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01}`.",
            "- Madelon reference: 200 samples, 5,000 features, 5 informative, 20 redundant, 25 repeated.",
            "- Adaptive Madelon variants: 15 informative, 10 redundant, 10 repeated; reduce features from "
            "5,000 to 2,000 if baseline AUC remains below 0.80, then increase samples from 200 to 500.",
            "- Methods: baseline ExtraTrees, random peeling, simulated annealing (SA), and genetic algorithm (GA).",
            "",
            "## Results: SNR tuning",
            "",
            f"Source: `{snr_dir}`",
            "",
            _markdown_table(_snr_summary_table(snr)),
            "",
            "### AUC_all by SNR",
            "",
            _markdown_table(_snr_per_level_table(snr)),
            "",
            "The full-feature baseline is stable near 0.89 through SNR=0.10, declines to 0.856 at 0.05, "
            "and reaches 0.702 at 0.01. Feature selection remains substantially more robust at the lowest SNR "
            "(baseline `AUC_FS=0.930` at 0.01). SA and GA produce the lowest all-feature AUC on average "
            "while retaining high ground-truth AUC, consistent with constructing hard but recoverable subsets.",
            "",
            "## Results: Madelon hardness and easiness",
            "",
            f"Reference source: `{madelon_dir}`",
            "",
            "The original configuration is hard (`AUC_all=0.618` baseline), but its signal is only partially "
            "recoverable (`AUC_FS=0.690`). Increasing informative variables and reducing redundant/repeated "
            "variables improved recoverability but did not immediately make the full feature space easy.",
            "",
            _markdown_table(_madelon_baseline_table(easiness)),
            "",
            f"Adaptive comparison source: `{easiness_dir}`",
            "",
            "All three adaptive configurations remained below the pre-specified 0.80 baseline-AUC hardness "
            "threshold. The final `n=500, p=2000` setting is closest to the target (`AUC_all=0.795`) while "
            "preserving strong selected-feature and active-feature performance.",
            "",
            "### Final candidate: n=500, p=2000",
            "",
            _markdown_table(_madelon_recommended_table(easiness)),
            "",
            "## Recommendations",
            "",
            "1. **Madelon benchmark:** use `n_samples=500`, `n_features=2000`, `n_informative=15`, "
            "`n_redundant=10`, and `n_repeated=10`. It is near the intended 0.80 all-feature difficulty "
            "boundary but permits strong recovery after feature selection (`AUC_FS=0.898` for the baseline). "
            "If a clearly easier setting is required, increase the sample size beyond 500 rather than reducing "
            "the feature count further.",
            "2. **SNR tuning:** use `SNR=0.05` for a moderate-noise benchmark: baseline all-feature AUC is "
            "0.856 while the ground-truth signal remains near-perfect. Use `SNR=0.01` as a stress test: "
            "all-feature AUC is 0.702 but selected features still achieve 0.930 AUC. Values at or above 0.10 "
            "are comparatively easy for this generator.",
            "3. **Interpretation caveat:** these are single seeded train/test comparisons. Before treating "
            "small differences as definitive, repeat the recommended settings across multiple seeds or "
            "cross-validation folds and report mean and uncertainty.",
            "",
        ]
    )


def _style_document(document) -> None:
    document.styles["Normal"].font.name = "Calibri"
    document.styles["Normal"].font.size = Pt(10)
    for style_name in ("Title", "Heading 1", "Heading 2"):
        document.styles[style_name].font.name = "Calibri"


def _add_heading(document, text: str, level: int) -> None:
    heading = document.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(*BLUE)


def _add_paragraph(document, text: str, bold: bool = False) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(10)


def _add_table(document, dataframe: pd.DataFrame, caption: str) -> None:
    _add_paragraph(document, caption, bold=True)
    table = document.add_table(rows=1, cols=len(dataframe.columns))
    table.style = "Table Grid"
    for index, column in enumerate(dataframe.columns):
        table.rows[0].cells[index].text = str(column)
    for row in dataframe.itertuples(index=False):
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = _format_value(value)


def _add_picture(document, image_path: Path, caption: str) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Expected plot was not found: {image_path}")
    document.add_picture(str(image_path), width=Inches(6.8))
    paragraph = document.add_paragraph(caption)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def main() -> None:
    args = _parse_args()
    snr_dir = _resolve_run_dir(Path(args.snr_output_root), "snr_impact_results.csv")
    madelon_dir = _resolve_run_dir(Path(args.madelon_output_root), "madelon_hardening_results.csv")
    easiness_dir = _resolve_run_dir(Path(args.easiness_output_root), "madelon_easiness_comparison.csv")
    snr = pd.read_csv(snr_dir / "snr_impact_results.csv")
    madelon = pd.read_csv(madelon_dir / "madelon_hardening_results.csv")
    easiness = pd.read_csv(easiness_dir / "madelon_easiness_comparison.csv")

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(
        _build_markdown(snr_dir, madelon_dir, easiness_dir, snr, madelon, easiness),
        encoding="utf-8",
    )

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading("Thesis Progress Update: SNR and Madelon Experiments", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("Synthetic feature-selection benchmark hardening").alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Scope and theoretical rationale", 1)
    _add_paragraph(
        document,
        "AUC measures the probability that a positive sample is ranked above a negative one; 0.5 is chance. "
        "The spiked-covariance experiment varies SNR (signal energy divided by noise energy), so decreasing "
        "SNR should reduce signal distinguishability. The Madelon-like experiment separates informative, "
        "redundant/repeated, and noise features. AUC_all measures full-space difficulty; AUC_FS measures "
        "recoverable signal after feature selection.",
    )

    _add_heading(document, "2. Experimental design", 1)
    _add_paragraph(
        document,
        "The SNR sweep used 200 samples, 5,000 features, 50 active features, and SNR values from 2.0 to 0.01. "
        "The Madelon reference used n=200, p=5,000, 5 informative, 20 redundant, and 25 repeated features. "
        "Adaptive variants used 15 informative, 10 redundant, and 10 repeated features, with p reduced to "
        "2,000 and n increased to 500 only when baseline AUC_all remained below 0.80.",
    )
    _add_paragraph(document, "Methods: baseline ExtraTrees, random peeling, simulated annealing, and genetic algorithm.")

    _add_heading(document, "3. SNR results and tuning effect", 1)
    _add_table(document, _snr_summary_table(snr), "Table 1. Mean performance across all eight SNR levels")
    _add_table(document, _snr_per_level_table(snr), "Table 2. AUC_all by SNR and method")
    _add_picture(document, snr_dir / "plots" / "snr_impact_trends.png", "Figure 1. SNR trends for all-feature, selected-feature, and ground-truth AUC.")
    _add_paragraph(
        document,
        "The baseline all-feature AUC falls from approximately 0.89 at SNR>=0.10 to 0.856 at 0.05 and 0.702 "
        "at 0.01. The selected-feature baseline remains 0.930 at 0.01, showing that low SNR primarily makes "
        "the full feature space difficult rather than removing the latent signal.",
    )

    _add_heading(document, "4. Madelon results and adaptive comparison", 1)
    _add_table(document, _madelon_baseline_table(easiness), "Table 3. Baseline behavior across original and adaptive Madelon configurations")
    _add_table(document, _madelon_recommended_table(easiness), "Table 4. Method comparison for the final candidate (n=500, p=2000)")
    _add_picture(
        document,
        madelon_dir / "plots" / "madelon_hardening_comparison.png",
        "Figure 2. Original Madelon-like hardening comparison.",
    )
    _add_picture(
        document,
        easiness_dir / "plots" / "madelon_easiness_comparison.png",
        "Figure 3. Original versus adaptive Madelon configurations.",
    )
    _add_paragraph(
        document,
        "All adaptive configurations remained below the 0.80 baseline-AUC criterion. The n=500, p=2000 variant "
        "is closest at 0.795, while its baseline AUC_FS is 0.898 and AUC over all active features is 0.919.",
    )

    _add_heading(document, "5. Recommended next settings", 1)
    _add_paragraph(
        document,
        "Madelon: use n_samples=500, n_features=2000, n_informative=15, n_redundant=10, and n_repeated=10. "
        "This is close to the intended hardness boundary while preserving recoverable signal. If a clearly "
        "easier setting is needed, increase n beyond 500 before reducing p further.",
    )
    _add_paragraph(
        document,
        "SNR: use 0.05 as the moderate-noise benchmark and 0.01 as the stress test. SNR>=0.10 is relatively "
        "easy for this generator. Repeat the selected configurations over multiple seeds or folds before "
        "drawing inferential conclusions from small differences.",
    )
    document.save(str(docx_path))
    print(f"Saved Markdown report: {markdown_path}")
    print(f"Saved DOCX report: {docx_path}")


if __name__ == "__main__":
    main()
