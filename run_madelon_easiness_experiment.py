#!/usr/bin/env python3
"""Compare the original Madelon-like data with adaptively easier variants."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from run_snr_impact_experiment import (
    LABEL_SIZE,
    LEGEND_SIZE,
    LINE_WIDTH,
    MARKER_SIZE,
    METHOD_STYLES,
    TICK_SIZE,
    TITLE_SIZE,
    _timestamped_run_dir,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and compare progressively easier Madelon-like datasets."
    )
    parser.add_argument(
        "--reference-results",
        type=str,
        default="output/madelon_hardening_experiment/2026-07-21_01-30-05/madelon_hardening_results.csv",
        help="Results CSV for the original Madelon-like reference dataset.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hardness-auc-threshold", type=float, default=0.80)
    parser.add_argument("--output-root", type=str, default="output/madelon_easiness_experiment")
    return parser.parse_args()


def _run_command(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _run_candidate(
    *,
    name: str,
    n_samples: int,
    n_features: int,
    n_informative: int,
    n_redundant: int,
    n_repeated: int,
    output_dir: Path,
    seed: int,
) -> tuple[pd.DataFrame, Path, Path]:
    data_path = output_dir / "datasets" / f"{name}.npz"
    candidate_output_root = output_dir / "candidate_runs" / name
    _run_command(
        [
            sys.executable,
            "generate_madelon_dataset.py",
            "--n-samples",
            str(n_samples),
            "--n-features",
            str(n_features),
            "--n-informative",
            str(n_informative),
            "--n-redundant",
            str(n_redundant),
            "--n-repeated",
            str(n_repeated),
            "--seed",
            str(seed),
            "--output",
            str(data_path),
        ]
    )
    _run_command(
        [
            sys.executable,
            "run_madelon_hardening_experiment.py",
            "--data-path",
            str(data_path),
            "--seed",
            str(seed),
            "--output-root",
            str(candidate_output_root),
        ]
    )
    candidate_run_dir = max(
        (path for path in candidate_output_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    return (
        pd.read_csv(candidate_run_dir / "madelon_hardening_results.csv"),
        data_path,
        candidate_run_dir,
    )


def _add_scenario(
    results: pd.DataFrame,
    *,
    scenario: str,
    n_samples: int,
    n_features: int,
    n_informative: int,
    n_redundant: int,
    n_repeated: int,
) -> pd.DataFrame:
    annotated = results.copy()
    annotated.insert(0, "scenario", scenario)
    annotated.insert(1, "n_samples", n_samples)
    annotated.insert(2, "n_features", n_features)
    annotated.insert(3, "n_informative", n_informative)
    annotated.insert(4, "n_redundant", n_redundant)
    annotated.insert(5, "n_repeated", n_repeated)
    return annotated


def _baseline_auc(results: pd.DataFrame) -> float:
    baseline = results.loc[results["method"] == "Baseline", "auc_all"]
    if baseline.empty:
        raise ValueError("Candidate results do not contain a Baseline row.")
    return float(baseline.iloc[0])


def _plot_comparison(results: pd.DataFrame, output_path: Path) -> None:
    metrics = (
        ("auc_all", "AUC all features"),
        ("auc_fs", "AUC after FS"),
        ("auc_gt_all", "AUC all active features"),
    )
    scenarios = results["scenario"].drop_duplicates().tolist()
    fig, axes = plt.subplots(1, len(metrics), figsize=(22, 6), sharex=True)

    for axis, (metric, title) in zip(axes, metrics):
        for method, part in results.groupby("method", sort=False):
            style = METHOD_STYLES.get(method, {"color": "tab:gray", "marker": "o"})
            ordered = part.set_index("scenario").reindex(scenarios).reset_index()
            axis.plot(
                range(len(scenarios)),
                ordered[metric],
                marker=style["marker"],
                linewidth=LINE_WIDTH,
                markersize=MARKER_SIZE,
                color=style["color"],
                label=method,
            )
        axis.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
        axis.set_ylabel("AUC", fontsize=LABEL_SIZE, fontweight="bold")
        axis.set_ylim(0.0, 1.05)
        axis.set_xticks(range(len(scenarios)))
        axis.set_xticklabels(scenarios, rotation=25, ha="right")
        axis.grid(True, alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, fontsize=LEGEND_SIZE, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    output_dir = _timestamped_run_dir(Path(args.output_root))
    (output_dir / "datasets").mkdir(exist_ok=True)
    (output_dir / "candidate_runs").mkdir(exist_ok=True)

    reference_path = Path(args.reference_results).expanduser().resolve()
    reference_results = pd.read_csv(reference_path)
    for required_column in ("f1_fs", "recall_fs"):
        if required_column not in reference_results.columns:
            reference_results[required_column] = pd.NA

    comparisons = []
    decisions: list[dict[str, Any]] = []
    candidate_specs = {
        "1": {"n_samples": 200, "n_features": 5000, "n_informative": 5, "n_redundant": 10, "n_repeated": 10},
        "2": {"n_samples": 260, "n_features": 3400, "n_informative": 3, "n_redundant": 28, "n_repeated": 17},
        "3": {"n_samples": 260, "n_features": 3400, "n_informative": 5, "n_redundant": 26, "n_repeated": 17},
        "4": {"n_samples": 200, "n_features": 5000, "n_informative": 15, "n_redundant": 10, "n_repeated": 10},
        "5": {"n_samples": 500, "n_features": 2000, "n_informative": 15, "n_redundant": 10, "n_repeated": 10},
    }

    for name, spec in candidate_specs.items():
        n_samples = spec["n_samples"]
        n_features = spec["n_features"]
        n_informative = spec["n_informative"]
        n_redundant = spec["n_redundant"]
        n_repeated = spec["n_repeated"]
        file_name = f"madelon_n{n_samples}_p{n_features}_i{n_informative}_r{n_redundant}_q{n_repeated}"
        candidate_results, data_path, candidate_run_dir = _run_candidate(
            name=file_name,
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_repeated=n_repeated,
            output_dir=output_dir,
            seed=args.seed,
        )
        baseline_auc = _baseline_auc(candidate_results)
        comparisons.append(
            _add_scenario(
                candidate_results,
                scenario=name,
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_informative,
                n_redundant=n_redundant,
                n_repeated=n_repeated,
            )
        )
        is_hard = baseline_auc < args.hardness_auc_threshold
        decisions.append(
            {
                "scenario": name,
                "data_path": str(data_path),
                "candidate_run_dir": str(candidate_run_dir),
                "baseline_auc_all": baseline_auc,
                "hardness_auc_threshold": args.hardness_auc_threshold,
                "is_hard": is_hard,
            }
        )
        # if not is_hard:
        #     break

    comparison_df = pd.concat(comparisons, ignore_index=True)
    comparison_csv = output_dir / "madelon_easiness_comparison.csv"
    decision_json = output_dir / "madelon_easiness_decisions.json"
    plot_path = output_dir / "plots" / "madelon_easiness_comparison.png"
    comparison_df.to_csv(comparison_csv, index=False)
    _plot_comparison(comparison_df, plot_path)
    with decision_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "reference_results": str(reference_path),
                "hardness_auc_threshold": args.hardness_auc_threshold,
                "decisions": decisions,
            },
            handle,
            indent=2,
        )

    print("Saved Madelon easiness comparison artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- comparison_csv: {comparison_csv}")
    print(f"- decision_json: {decision_json}")
    print(f"- plot: {plot_path}")


if __name__ == "__main__":
    main()
