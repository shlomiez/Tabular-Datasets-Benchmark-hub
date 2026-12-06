#!/usr/bin/env python3
"""Build the Report 3.2 advisor document from the refactored dataset-hardening benchmark.

Report 3.2 refactors the old three-track Report 3 (build_report3_hardening_report.py,
run_hardening_benchmark.py) down to the two tracks specified for Experiment 3.2 -- Model 1
(non-redundant spiked covariance, 5 randomly-placed active features) and Model 2
(redundancy-free Madelon, Optuna-tuned to an easy baseline) -- and applies the Report 3.1
standards: multi-seed (>=3 seeds) mean +/- std reporting, the AUC_AFTER_FS metric name, and
Scenario B (k=|GT|, exact-budget) as the only FS-evaluation scenario (no k=50 budget run).

Reuses the docx-building helpers already written for build_snr_madelon_report.py -- no
report-3.2 template exists in this environment.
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

TRACK_ORDER = ["spiked", "madelon"]
TRACK_TITLES = {
    "spiked": "Model 1: Non-Redundant Spiked Covariance",
    "madelon": "Model 2: Redundancy-Free Madelon (Optuna-Tuned Easy Baseline)",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Report 3.2 dataset-hardening benchmark document.")
    parser.add_argument("--benchmark-output-root", default="output/hardening_benchmark_3_2")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-3.2-hardening.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-3.2-hardening.md")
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
                "AUC_gt_all": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
                "AUC_gt_info": _fmt_mu_sigma(row["auc_gt_info_mean"], row["auc_gt_info_std"]),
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


def _snr_sweep_table(track_df: pd.DataFrame) -> pd.DataFrame:
    """Model 1's SNR-sweep table: one row per (SNR, method), Scenario B only.

    Unlike Model 2 (single dataset configuration), Model 1 re-runs the full
    Baseline/Peeling/SA/GA hardening protocol at every SNR sweep point, so the report
    table needs the SNR as an explicit row dimension rather than one row per method.
    """
    part = track_df.copy()
    part["sweep_value"] = pd.to_numeric(part["sweep_value"], errors="coerce")
    part = part.sort_values(["sweep_value", "method"])
    methods = _method_order(part["method"].unique().tolist())
    rows = []
    for snr in sorted(part["sweep_value"].unique()):
        for method in methods:
            row = part.loc[(part["sweep_value"] == snr) & (part["method"] == method)]
            if row.empty:
                continue
            row = row.iloc[0]
            rows.append(
                {
                    "SNR": f"{snr:g}",
                    "Method": method,
                    "N (subset size)": _fmt_mu_sigma(row["dataset_size_n_mean"], row["dataset_size_n_std"], 1),
                    "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                    "AUC_gt_all": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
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


def _spiked_data_description(config: dict, gt_size: int, constraints: dict) -> str:
    snr_values = config.get("spiked_snr_values")
    snr_text = (
        f"swept over {len(snr_values)} SNR values ({', '.join(f'{v:g}' for v in snr_values)})"
        if snr_values
        else f"SNR={config['spiked_snr']:g}"
    )
    return (
        f"Re-run of Experiment 2 (the original SNR-sweep hardening experiment), refactored to the "
        f"non-redundant design: sparse spiked-covariance model, N={config['spiked_n_samples']} "
        f"({int(config['spiked_n_samples'] * config['train_size'])} pool / "
        f"{int(config['spiked_n_samples'] * (1 - config['train_size']))} test), "
        f"P={config['spiked_p_features']} observed features, {config['spiked_n_spikes']} latent spikes "
        f"== |GT|={gt_size} active features (one spike per active feature, so there is no redundancy/"
        f"correlation block the way the original 3-spikes/50-active-feature design had), {snr_text}. At "
        f"every SNR point the full Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm "
        f"hardening protocol is re-run across all seeds. The {gt_size} active column indices are drawn "
        f"uniformly at random out of P for every seed (not fixed at indices 0..{gt_size - 1}), so no FS "
        f"algorithm can exploit positional bias. Hardening searches for a "
        f">= {constraints['min_dataset_size']}-sample training subset that pushes AUC_all down towards "
        f"the <= {constraints['max_auc_all']:g} target while keeping the GT-only oracle AUC "
        f">= {constraints['min_auc_gt']:g}."
    )


def _madelon_data_description(config: dict, madelon_config: dict, gt_size: int, constraints: dict) -> str:
    n_samples = madelon_config["n_samples"]
    train_n = int(round(n_samples * config["train_size"]))
    test_n = n_samples - train_n
    class_sep = madelon_config.get("class_sep", 1.0)
    return (
        f"Redundancy-free Madelon-like data (sklearn make_classification, n_redundant=0, n_repeated=0, "
        f"so the active set equals the informative set exactly): the easy baseline configuration was "
        f"located via a 60-trial Optuna search over n_samples/n_features/n_informative only -- class_sep "
        f"is held fixed at make_classification's own default ({class_sep:g}), not searched -- "
        f"scored on the MEAN ExtraTrees AUC_all across the 3 evaluation seeds (42, 43, 44) with each "
        f"seed re-drawing its own dataset, so the winning configuration is consistently easy rather than "
        f"easy for one lucky seed. Winning configuration: N={n_samples} "
        f"({train_n} pool / {test_n} test), P={madelon_config['n_features']} features, "
        f"n_informative=|GT|={gt_size}, class_sep={class_sep:g} (fixed). Feature columns are "
        f"randomly permuted after generation (generate_madelon_like_dataset's shuffle_features=True), so "
        f"the {gt_size} informative columns land at random positions rather than the first {gt_size}. "
        f"Hardening then searches for a >= {constraints['min_dataset_size']}-sample training subset that "
        f"pushes AUC_all down towards <= {constraints['max_auc_all']:g} while keeping the GT-oracle AUC "
        f">= {constraints['min_auc_gt']:g} (auc_gt_all == auc_gt_info here since redundant/repeated=0)."
    )


def _build_markdown(run_dir: Path, summary: pd.DataFrame, tracks: list[str], run_config: dict) -> str:
    config = run_config["config"]
    madelon_config = run_config.get("madelon_config")
    constraints = run_config["constraints"]

    lines = [
        "# Report 3.2: Dataset Hardening Benchmark (Refactored, Two Tracks, Multi-Seed)",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Scope",
        "",
        "Refactor of Report 3's hardening benchmark down to the two Experiment 3.2 tracks (Model 1: "
        "spiked covariance, Model 2: redundancy-free Madelon), each run across "
        f"{len(config['seeds'])} seeds ({config['seeds']}) and reported as mean +/- std. Each track runs "
        "Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm sample-selection hardening. "
        "Feature selection is evaluated **only** under the exact-budget Scenario B (`k=|GT|`) -- the "
        "k=50 budget-constrained scenario from Report 3 is dropped, since forcing a fixed k=50 budget "
        "regardless of the true support size reintroduces the noise-overfitting and precision-ceiling "
        "artifacts Report 3.1 identified. The FS-recovery AUC column is named `AUC_AFTER_FS` "
        "(renamed from `AUC_FS`) throughout, alongside `Precision_FS`, `Recall_FS`, and `F1_FS`.",
        "",
    ]
    for track in tracks:
        track_df = summary.loc[summary["track"] == track]
        gt_size = _gt_size(track_df)
        is_swept = track_df["sweep_value"].nunique() > 1
        lines += [
            f"## {TRACK_TITLES.get(track, track)}",
            "",
            _spiked_data_description(config, gt_size, constraints)
            if track == "spiked"
            else _madelon_data_description(config, madelon_config, gt_size, constraints),
            "",
            f"Ground-truth support size `|GT| = {gt_size}` -> exact-budget FS uses `k = {gt_size}`.",
            "",
        ]
        if is_swept:
            lines += [
                "### SNR sweep, Scenario B (k=|GT|) exact-budget FS (mean ± std)",
                "",
                _markdown_table(_snr_sweep_table(track_df)),
                "",
            ]
        else:
            lines += [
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
    tracks = [t for t in TRACK_ORDER if t in summary["track"].unique()]
    if not tracks:
        raise ValueError(f"No known tracks (spiked, madelon) found in {run_dir / 'hardening_summary_mu_sigma.csv'}")
    missing = [t for t in TRACK_ORDER if t not in tracks]
    if missing:
        raise ValueError(
            f"Report 3.2 requires both spiked and madelon tracks; missing {missing} in {run_dir}. "
            "Re-run run_hardening_benchmark.py --track spiked madelon --scenario-b-only."
        )

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text(_build_markdown(run_dir, summary, tracks, run_config), encoding="utf-8")

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    config = run_config["config"]
    madelon_config = run_config.get("madelon_config")
    constraints = run_config["constraints"]

    document = Document()
    _style_document(document)
    title = document.add_heading("Report 3.2: Dataset Hardening Benchmark", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Refactored two-track hardening benchmark (Model 1: spiked covariance, Model 2: redundancy-free "
        "Madelon), multi-seed, exact-budget FS scenario only"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Global refactoring standards applied", 1)
    _add_paragraph(
        document,
        f"Multi-seed evaluation: every track runs across {len(config['seeds'])} seeds "
        f"({config['seeds']}), all metrics reported as mean +/- std over seeds.",
    )
    _add_paragraph(
        document,
        "Random ground-truth placement (anti-bias): Model 1 draws its 5 active spike columns uniformly "
        "at random out of P=5000 per seed (not fixed at indices 0..4). Model 2 generates data with "
        "make_classification (informative features first), then applies a random column permutation and "
        "remaps the informative-feature index set to their post-shuffle positions, so no FS algorithm "
        "can exploit column-position bias in either track.",
    )
    _add_paragraph(
        document,
        "Renamed metric: the FS-recovery AUC column is AUC_AFTER_FS (was AUC_FS in Report 3), reported "
        "alongside Precision_FS, Recall_FS, and F1_FS in every evaluation table.",
    )
    _add_paragraph(
        document,
        "Exact budget (Scenario B only): the FS algorithm budget is strictly k=|GT| for every "
        "evaluation and hardening run in this report -- ANOVA, ExtraTrees, and LinearSVC each select "
        "exactly |GT| features, with no separate k=50 budget-constrained scenario. This removes the "
        "artificial precision ceiling (precision_fs = TP/k) and the noise-driven AUC degradation that "
        "a fixed k=50 budget causes when |GT| is much smaller than 50.",
    )
    _add_paragraph(
        document,
        f"Hardening protocol (both tracks): Baseline (full training pool, no selection), Random Peeling "
        f"(iterative stratified subsampling until AUC_all drops below "
        f"{constraints['max_auc_all']:g} or the pool hits tau samples), Simulated Annealing, and Genetic "
        f"Algorithm sample-subset search. SA/GA optimize a penalized cost that rewards a smaller, harder "
        f"(low AUC_all) subset while enforcing AUC_gt >= {constraints['min_auc_gt']:g}, subset size "
        f">= {constraints['min_dataset_size']}, and a minority-class ratio "
        f">= {constraints['min_minority_ratio']:g}.",
    )
    _add_paragraph(document, f"Source run directory: {run_dir}")

    for section_index, track in enumerate(tracks, start=2):
        track_df = summary.loc[summary["track"] == track]
        gt_size = _gt_size(track_df)
        is_swept = track_df["sweep_value"].nunique() > 1
        _add_heading(document, f"{section_index}. {TRACK_TITLES.get(track, track)}", 1)
        _add_paragraph(
            document,
            _spiked_data_description(config, gt_size, constraints)
            if track == "spiked"
            else _madelon_data_description(config, madelon_config, gt_size, constraints),
        )
        _add_paragraph(document, f"Ground-truth support size |GT| = {gt_size} -> exact-budget FS uses k = {gt_size}.")
        if is_swept:
            _add_table(document, _snr_sweep_table(track_df), "SNR sweep, Scenario B (k=|GT|) exact-budget FS (mean ± std)")
            plot_path = run_dir / "plots" / f"{track}_snr_sweep.png"
            picture_caption = f"Figure: {TRACK_TITLES.get(track, track)} -- hardening vs. SNR sweep."
        else:
            _add_table(document, _core_table(track_df), "Sample-selection outcome and GT recovery (mean ± std)")
            _add_table(document, _scenario_b_table(track_df), "Scenario B: k=|GT| exact-budget FS (mean ± std)")
            plot_path = run_dir / "plots" / f"{track}_fs_scenario_comparison.png"
            picture_caption = f"Figure: {TRACK_TITLES.get(track, track)} -- hardening method comparison."
        if plot_path.exists():
            _add_picture(document, plot_path, picture_caption)

    document.save(str(docx_path))
    print(f"Saved Markdown report: {markdown_path}")
    print(f"Saved DOCX report: {docx_path}")


if __name__ == "__main__":
    main()
