#!/usr/bin/env python3
"""Build the Report 3.2.2 advisor document: non-linear (hypercube) Madelon hardening.

Report 3.2.2 refines Report 3.2's Model 2 (redundancy-free Madelon) track: instead of
letting Optuna find the smallest n_informative that clears an easy baseline, it locks the
ground-truth support at exactly 5 active features (n_informative=5, n_redundant=0,
n_repeated=0) and keeps n_clusters_per_class=2 with make_classification's hypercube=True
default -- so the 5 active features must jointly determine class membership via which
hypercube-vertex cluster a sample falls near (non-linear feature synergy), rather than via
any single feature's marginal separability. Optuna then searches only n_samples, n_features,
and class_sep for a configuration that maximizes the baseline (all-feature) AUC_all with a
soft target of >=0.75, while keeping the GT-only oracle AUC_gt >=0.90 (as close to 1.0 as
possible). Simulated Annealing and Genetic Algorithm hardening are then re-run on the locked
configuration across 3 seeds, evaluated only under the exact-budget Scenario B (k=|GT|=5).

Reuses the docx-building helpers already written for build_snr_madelon_report.py.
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
from src.hardening import METHOD_STYLES
from src.utils import ensure_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Report 3.2.2 non-linear Madelon hardening document.")
    parser.add_argument("--benchmark-output-root", default="output/hardening_benchmark_3_2_2")
    parser.add_argument("--optuna-output-root", default="output/madelon_nonlinear_optuna")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-3.2.2-hardening.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-3.2.2-hardening.md")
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
    part = track_df.set_index("method")
    methods = _method_order(part.index.tolist())
    rows = []
    for method in methods:
        row = part.loc[method]
        rows.append(
            {
                "Method": method,
                "N (subset size)": _fmt_mu_sigma(row["dataset_size_n_mean"], row["dataset_size_n_std"], 1),
                "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "AUC_gt": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
            }
        )
    return pd.DataFrame(rows)


def _scenario_b_table(track_df: pd.DataFrame) -> pd.DataFrame:
    part = track_df.set_index("method")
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
    return int(track_df["fs_k_mean"].iloc[0])


def _load_run_config(run_dir: Path) -> dict:
    with (run_dir / "hardening_summary.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_optuna_summary(optuna_root: Path) -> dict:
    run_dir = _resolve_run_dir(Path(optuna_root), "best_config.json")
    with (run_dir / "best_config.json").open("r", encoding="utf-8") as handle:
        return json.load(handle), run_dir


def _data_description(config: dict, madelon_config: dict, optuna_summary: dict, gt_size: int, constraints: dict) -> str:
    n_samples = madelon_config["n_samples"]
    train_n = int(round(n_samples * config["train_size"]))
    test_n = n_samples - train_n
    class_sep = madelon_config.get("class_sep", 1.0)
    searched = optuna_summary["searched"]
    target = optuna_summary["target"]
    metrics = optuna_summary["selected_metrics"]
    return (
        f"Non-linear, redundancy-free Madelon-like data (sklearn make_classification, "
        f"n_redundant=0, n_repeated=0, n_informative=|GT|={gt_size} fixed): unlike the Report 3.2 "
        f"search (which let n_informative float down to a minimal-GT winner), the ground-truth "
        f"support is locked at exactly {gt_size} active features, and n_clusters_per_class=2 together "
        f"with make_classification's hypercube=True default is preserved deliberately, so the "
        f"{gt_size} active features must jointly encode class membership through which hypercube-vertex "
        f"cluster a sample falls near -- a non-linear, multi-feature-synergy structure (no single "
        f"active feature is marginally informative on its own) rather than a linearly separable one. "
        f"Optuna searched only n_samples ∈ [{searched['n_samples_range'][0]}, "
        f"{searched['n_samples_range'][1]}] (step {searched['n_samples_range'][2]}), n_features ∈ "
        f"[{searched['n_features_range'][0]}, {searched['n_features_range'][1]}] (step "
        f"{searched['n_features_range'][2]}), and class_sep ∈ [{searched['class_sep_range'][0]:g}, "
        f"{searched['class_sep_range'][1]:g}], scoring each trial on the MEAN ExtraTrees AUC_all across "
        f"{len(target['eval_seeds'])} evaluation seeds ({target['eval_seeds']}) with each seed re-drawing "
        f"its own dataset. The objective maximized AUC_all with a soft target of "
        f">= {target['min_auc_all']:g} while requiring the GT-only oracle AUC_gt to stay "
        f">= {target['min_auc_gt']:g} (as close to 1.0 as the search could manage). Winning configuration: "
        f"N={n_samples} ({train_n} pool / {test_n} test), P={madelon_config['n_features']} features, "
        f"n_informative=|GT|={gt_size}, class_sep={class_sep:.3f}, achieving AUC_all="
        f"{metrics['auc_all_mean']:.3f} ± {metrics['auc_all_std']:.3f} and AUC_gt="
        f"{metrics['auc_gt_mean']:.3f} ± {metrics['auc_gt_std']:.3f} across the evaluation seeds. "
        f"Feature columns are randomly permuted after generation (generate_madelon_like_dataset's "
        f"shuffle_features=True), so the {gt_size} active columns land at random positions. Hardening then "
        f"searches for a >= {constraints['min_dataset_size']}-sample training subset that pushes AUC_all "
        f"down towards <= {constraints['max_auc_all']:g} while keeping the GT-oracle AUC "
        f">= {constraints['min_auc_gt']:g} (auc_gt_all == auc_gt_info here since redundant/repeated=0)."
    )


def _build_markdown(run_dir: Path, track_df: pd.DataFrame, run_config: dict, optuna_summary: dict) -> str:
    config = run_config["config"]
    madelon_config = run_config.get("madelon_config")
    constraints = run_config["constraints"]
    gt_size = _gt_size(track_df)

    lines = [
        "# Report 3.2.2: Dataset Hardening Benchmark (Madelon, Non-Linear Hypercube Focus)",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Scope",
        "",
        "Refinement of Report 3.2's Model 2 (redundancy-free Madelon) track: the ground-truth support "
        f"is locked at exactly |GT|=5 active features (n_informative=5, n_redundant=0, n_repeated=0), and "
        "n_clusters_per_class=2 with make_classification's hypercube=True default is deliberately "
        "preserved, so the 5 active features encode class membership only jointly (via hypercube-vertex "
        "cluster membership) -- enforcing genuine multi-feature, non-linear synergy rather than "
        f"single-feature marginal separability. Run across {len(config['seeds'])} seeds ({config['seeds']}) "
        "and reported as mean +/- std. Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm "
        "sample-selection hardening is run on the locked configuration; feature selection is evaluated "
        "only under the exact-budget Scenario B (`k=|GT|=5`). The FS-recovery AUC column is named "
        "`AUC_AFTER_FS` (renamed from `AUC_FS`).",
        "",
        "## Model 2: Non-Linear (Hypercube) Redundancy-Free Madelon",
        "",
        _data_description(config, madelon_config, optuna_summary, gt_size, constraints),
        "",
        f"Ground-truth support size `|GT| = {gt_size}` -> exact-budget FS uses `k = {gt_size}`.",
        "",
        "### Sample-selection outcome and GT recovery",
        "",
        _markdown_table(_core_table(track_df)),
        "",
        "### Scenario B: k=|GT| exact-budget FS (mean ± std)",
        "",
        _markdown_table(_scenario_b_table(track_df)),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = _parse_args()
    run_dir = _resolve_run_dir(Path(args.benchmark_output_root), "hardening_summary_mu_sigma.csv")
    summary = pd.read_csv(run_dir / "hardening_summary_mu_sigma.csv")
    run_config = _load_run_config(run_dir)
    optuna_summary, optuna_run_dir = _load_optuna_summary(Path(args.optuna_output_root))

    track_df = summary.loc[summary["track"] == "madelon"]
    if track_df.empty:
        raise ValueError(f"No madelon track rows found in {run_dir / 'hardening_summary_mu_sigma.csv'}")

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(_build_markdown(run_dir, track_df, run_config, optuna_summary), encoding="utf-8")

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    config = run_config["config"]
    madelon_config = run_config.get("madelon_config")
    constraints = run_config["constraints"]
    gt_size = _gt_size(track_df)

    document = Document()
    _style_document(document)
    title = document.add_heading("Report 3.2.2: Dataset Hardening Benchmark", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Madelon non-linear focus: locked |GT|=5 active features, hypercube=True multi-cluster "
        "structure preserved for genuine feature synergy, multi-seed, exact-budget FS scenario only"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. What changed from Report 3.2", 1)
    _add_paragraph(
        document,
        "Ground-truth support locked at |GT|=5: n_informative is fixed at exactly 5 (not searched down "
        "to a minimal-GT winner as in Report 3.2), matching the mission's structural constraint.",
    )
    _add_paragraph(
        document,
        "Strict non-linearity preserved: n_clusters_per_class=2 and make_classification's own "
        "hypercube=True default are kept, so the 5 active features must jointly determine class "
        "membership via which hypercube-vertex cluster a sample lands near. No single active feature "
        "carries much marginal signal on its own -- the classifier (and any FS selector) must capture "
        "multi-feature synergy, a materially harder recovery problem than a linear/single-feature signal.",
    )
    _add_paragraph(
        document,
        f"Optuna objective changed: rather than minimizing (1-AUC_all) subject to a single AUC_all floor, "
        f"the objective now maximizes AUC_all directly, subject to a soft target "
        f">= {optuna_summary['target']['min_auc_all']:g} and a GT-oracle floor "
        f">= {optuna_summary['target']['min_auc_gt']:g} (kept as close to 1.0 as the search allows). The "
        f"search space is n_samples, n_features, and class_sep only ({', '.join(optuna_summary['searched'].keys())}) "
        f"-- see the exact ranges below.",
    )
    _add_paragraph(
        document,
        f"Multi-seed evaluation: hardening runs across {len(config['seeds'])} seeds ({config['seeds']}), "
        "all metrics reported as mean +/- std.",
    )
    _add_paragraph(
        document,
        "Renamed metric: the FS-recovery AUC column is AUC_AFTER_FS (was AUC_FS), reported alongside "
        "Precision_FS, Recall_FS, and F1_FS. AUC_gt is the GT-only oracle ExtraTrees AUC.",
    )
    _add_paragraph(
        document,
        "Exact budget (Scenario B only): FS budget is strictly k=|GT|=5 for every evaluation and "
        "hardening run in this report.",
    )
    _add_paragraph(document, f"Optuna search source: {optuna_run_dir}")
    _add_paragraph(document, f"Hardening run source: {run_dir}")

    _add_heading(document, "2. Model 2: Non-Linear (Hypercube) Redundancy-Free Madelon", 1)
    _add_paragraph(document, _data_description(config, madelon_config, optuna_summary, gt_size, constraints))
    _add_paragraph(document, f"Ground-truth support size |GT| = {gt_size} -> exact-budget FS uses k = {gt_size}.")
    _add_table(document, _core_table(track_df), "Sample-selection outcome and GT recovery (mean ± std)")
    _add_table(document, _scenario_b_table(track_df), "Scenario B: k=|GT| exact-budget FS (mean ± std)")
    plot_path = run_dir / "plots" / "madelon_fs_scenario_comparison.png"
    if plot_path.exists():
        _add_picture(document, plot_path, "Figure: Model 2 (non-linear Madelon) -- hardening method comparison.")
    optuna_plot_path = optuna_run_dir / "plots" / "optuna_auc_trials.png"
    if optuna_plot_path.exists():
        _add_picture(document, optuna_plot_path, "Figure: Optuna search trajectory (AUC_all and AUC_gt per trial).")

    document.save(str(docx_path))
    print(f"Saved Markdown report: {markdown_path}")
    print(f"Saved DOCX report: {docx_path}")


if __name__ == "__main__":
    main()
