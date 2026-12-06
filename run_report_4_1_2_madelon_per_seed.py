#!/usr/bin/env python3
"""Run Phase 4.1.2: Madelon hardening with per-seed dataset regeneration.

Report 4.1 (run_madelon_hardening_experiment.py, since removed) loaded a single
statically-generated Madelon dataset (`data/madelon_lowsep_dataset(500,2000,10,1.3).npz`,
generated once with `random_state=42`) and reused it across all 3 evaluation seeds --
so "3 seeds" only varied the pool/test split and the SA/GA RNG, never the underlying data.

This script fixes that: for every evaluation seed s in {42, 43, 44}, it regenerates a brand
new Madelon dataset via `generate_madelon_like_dataset(..., random_state=s)` before running
Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm hardening, using the exact
same dual-constraint (`max(auc_all, auc_after_fs)` + `auc_gt` + size + balance) cost function
and dataset parameters (P=2000, N=500, |GT|=10, class_sep=1.3) as Report 4.1.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_madelon_like_dataset import generate_madelon_like_dataset
from src.hardening import (
    LEGEND_SIZE,
    METHOD_STYLES,
    TICK_SIZE,
    TITLE_SIZE,
    HardeningConstraints,
    adaptive_max_auc_all,
    build_subset_evaluator,
    evaluate_method_rows_per_selector,
    json_default,
    optimize_genetic_algorithm,
    optimize_simulated_annealing,
    row_is_feasible,
    split_pool_test,
    timestamped_run_dir,
)
from src.peeling import peeling_procedure
from src.utils import set_global_seed

MADELON_N_CLASSES = 2
MADELON_N_CLUSTERS_PER_CLASS = 2
MADELON_FLIP_Y = 0.01


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4.1.2: Madelon hardening with a fresh dataset regenerated per seed."
    )
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--n-features", type=int, default=2000)
    parser.add_argument("--n-informative", type=int, default=10)
    parser.add_argument("--class-sep", type=float, default=1.3)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--fs-k", type=int, default=10)
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument(
        "--low-auc-threshold",
        type=float,
        default=0.70,
        help="Fixed HD/hardness AUC threshold, matching Report 4.1's fixed 0.70 threshold "
        "(pass a negative value / omit-and-edit to fall back to the adaptive per-seed threshold).",
    )
    parser.add_argument("--min-gt-auc", type=float, default=0.90)
    parser.add_argument("--min-dataset-size", type=int, default=50)
    parser.add_argument("--min-minority-ratio", type=float, default=0.40)
    parser.add_argument("--sa-iters", type=int, default=1000)
    parser.add_argument("--sa-temp0", type=float, default=1.0)
    parser.add_argument("--sa-temp-min", type=float, default=1e-3)
    parser.add_argument("--ga-pop-size", type=int, default=50)
    parser.add_argument("--ga-generations", type=int, default=40)
    parser.add_argument("--ga-cxpb", type=float, default=0.8)
    parser.add_argument("--ga-mutpb", type=float, default=None)
    parser.add_argument("--output-root", type=str, default="output/madelon_hardening_4_1_2")
    return parser.parse_args()


def _generate_seed_dataset(
    seed: int, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a brand-new Madelon dataset for this seed (random_state=seed)."""
    X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = generate_madelon_like_dataset(
        n_samples=args.n_samples,
        n_features=args.n_features,
        n_informative=args.n_informative,
        n_redundant=0,
        n_repeated=0,
        n_classes=MADELON_N_CLASSES,
        n_clusters_per_class=MADELON_N_CLUSTERS_PER_CLASS,
        class_sep=args.class_sep,
        flip_y=MADELON_FLIP_Y,
        random_state=seed,
    )
    assert redundant_indices.size == 0 and repeated_indices.size == 0
    assert set(gt_indices.tolist()) == set(informative_indices.tolist()), (
        "Redundancy-free Madelon config must yield informative_indices == active_indices."
    )
    return X, y, informative_indices, gt_indices


def _tag_row(row: dict[str, Any], constraints: HardeningConstraints) -> dict[str, Any]:
    row["redundancy_gap"] = row["auc_gt_all"] - row["auc_gt_info"]
    row["feasible"] = row_is_feasible(row, constraints)
    return row


def _run_one_seed(seed: int, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Regenerate a fresh Madelon dataset for this seed, then run the full hardening protocol."""
    X, y, informative_indices, active_indices = _generate_seed_dataset(seed, args)
    X_pool, X_test, y_pool, y_test = split_pool_test(X, y, seed, args.train_size)
    fs_scenarios = [("k_gt", args.fs_k)]

    rows: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []

    baseline_rows = evaluate_method_rows_per_selector(
        "Baseline",
        X_pool,
        y_pool,
        X_test,
        y_test,
        seed,
        fs_scenarios,
        informative_indices,
        active_indices,
        {"seed": seed, "peeling_status": "not_run"},
    )

    low_auc_threshold = args.low_auc_threshold
    if low_auc_threshold is None or low_auc_threshold < 0:
        baseline_auc_all = baseline_rows[0]["auc_all"]
        baseline_auc_after_fs = max(row["auc_after_fs"] for row in baseline_rows)
        low_auc_threshold = adaptive_max_auc_all(baseline_auc_all, baseline_auc_after_fs)
    constraints = HardeningConstraints(
        max_auc_all=low_auc_threshold,
        min_auc_gt=args.min_gt_auc,
        min_dataset_size=args.min_dataset_size,
        min_minority_ratio=args.min_minority_ratio,
    )
    for row in baseline_rows:
        row["low_auc_threshold_resolved"] = low_auc_threshold
        rows.append(_tag_row(row, constraints))

    peel = peeling_procedure(
        X_train=X_pool,
        y_train=y_pool,
        X_test=X_test,
        y_test=y_test,
        tau=args.tau,
        low_auc_threshold=low_auc_threshold,
        random_state=seed,
    )
    X_peeled, y_peeled, peeling_status = peel["X_star"], peel["y_star"], peel["final_status"]
    for row in evaluate_method_rows_per_selector(
        "Random Peeling",
        X_peeled,
        y_peeled,
        X_test,
        y_test,
        seed,
        fs_scenarios,
        informative_indices,
        active_indices,
        {"seed": seed, "peeling_status": peeling_status},
    ):
        row["low_auc_threshold_resolved"] = low_auc_threshold
        rows.append(_tag_row(row, constraints))

    evaluator = build_subset_evaluator(
        X_pool, y_pool, X_test, y_test, active_indices, seed, constraints, fs_k=args.fs_k
    )
    sa_result = optimize_simulated_annealing(
        evaluate_subset=evaluator,
        n_pool=X_pool.shape[0],
        rng=np.random.default_rng(seed),
        iters=args.sa_iters,
        temp0=args.sa_temp0,
        temp_min=args.sa_temp_min,
    )
    ga_result = optimize_genetic_algorithm(
        evaluate_subset=evaluator,
        n_pool=X_pool.shape[0],
        rng=np.random.default_rng(seed + 1),
        pop_size=args.ga_pop_size,
        generations=args.ga_generations,
        cxpb=args.ga_cxpb,
        mutpb=args.ga_mutpb,
    )

    for result in (sa_result, ga_result):
        selected = np.flatnonzero(np.asarray(result.best_w, dtype=np.uint8))
        X_sub = X_pool[selected]
        y_sub = y_pool[selected]
        extra = {
            "seed": seed,
            "peeling_status": "not_applicable",
            "optimizer_feasible": bool(result.best_eval.is_feasible),
            "optimizer_cost": float(result.best_eval.cost),
            "optimizer_selected_size": int(result.best_eval.selected_size),
            "optimizer_total_penalty": float(result.best_eval.total_penalty),
            "optimizer_hardness_penalty": float(result.best_eval.hardness_penalty),
            "optimizer_size_penalty": float(result.best_eval.size_penalty),
            "optimizer_balance_penalty": float(result.best_eval.balance_penalty),
            "optimizer_gt_penalty": float(result.best_eval.gt_penalty),
        }
        for row in evaluate_method_rows_per_selector(
            result.method,
            X_sub,
            y_sub,
            X_test,
            y_test,
            seed,
            fs_scenarios,
            informative_indices,
            active_indices,
            extra,
        ):
            row["low_auc_threshold_resolved"] = low_auc_threshold
            rows.append(_tag_row(row, constraints))

        optimizer_rows.append(
            {
                "seed": seed,
                "method": result.method,
                "best": asdict(result.best_eval),
                "best_feasible": asdict(result.best_feasible_eval) if result.best_feasible_eval else None,
            }
        )

    return rows, optimizer_rows


def _summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    """Pick the FS selector whose auc_after_fs is best *on average across seeds* per method
    (seed-averaged-winner protocol, matching Report 4.1)."""
    shared_cols = ["dataset_size_n", "auc_all", "auc_gt_info", "auc_gt_all", "redundancy_gap"]
    fs_cols = ["auc_after_fs", "precision_fs", "recall_fs", "f1_fs"]

    shared_summary = results_df.groupby("method")[shared_cols].agg(["mean", "std"])
    shared_summary.columns = [f"{col}_{stat}" for col, stat in shared_summary.columns]
    shared_summary = shared_summary.reset_index()

    per_selector = results_df.groupby(["method", "fs_selector"])[fs_cols].agg(["mean", "std"])
    per_selector.columns = [f"{col}_{stat}" for col, stat in per_selector.columns]
    per_selector["n_seeds"] = results_df.groupby(["method", "fs_selector"]).size()
    per_selector = per_selector.reset_index()

    winners = per_selector.loc[per_selector.groupby("method")["auc_after_fs_mean"].idxmax()]

    summary = winners.merge(shared_summary, on="method", how="left")
    method_order = {name: idx for idx, name in enumerate(METHOD_STYLES)}
    summary["_order"] = summary["method"].map(method_order).fillna(len(method_order))
    summary = summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return summary


def _plot_madelon_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    ordered = summary_df.copy()
    ordered["method"] = pd.Categorical(ordered["method"], categories=list(METHOD_STYLES.keys()), ordered=True)
    ordered = ordered.sort_values("method")

    fig, axes = plt.subplots(2, 3, figsize=(22, 10))
    metric_specs = (
        ("dataset_size_n_mean", "Dataset size (N)", False),
        ("auc_all_mean", "AUC all features", True),
        ("auc_after_fs_mean", "AUC after FS", True),
        ("auc_gt_info_mean", "AUC GT informative", True),
        ("auc_gt_all_mean", "AUC GT all active", True),
        ("redundancy_gap_mean", "Redundancy gap", False),
    )

    x_positions = np.arange(len(ordered))
    colors = [METHOD_STYLES.get(method_name, {"color": "tab:gray"})["color"] for method_name in ordered["method"]]

    for axis, (metric_column, title, auc_like) in zip(axes.flatten(), metric_specs):
        values = ordered[metric_column].to_numpy(dtype=float)
        bars = axis.bar(x_positions, values, color=colors, alpha=0.85)
        axis.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
        axis.set_xticks(x_positions)
        axis.set_xticklabels(ordered["method"].tolist(), rotation=20, ha="right")
        axis.grid(True, axis="y", alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)
        if auc_like:
            axis.set_ylim(0.0, 1.05)

        for bar, value in zip(bars, values):
            offset = 0.01 if auc_like else max(0.02, abs(value) * 0.03)
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + offset,
                f"{value:.3f}" if auc_like else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=LEGEND_SIZE,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _print_summary_table(summary_df: pd.DataFrame, threshold: float) -> None:
    def fmt(mean: float, std: float, digits: int = 3) -> str:
        if pd.isna(mean):
            return "n/a"
        if pd.isna(std):
            return f"{mean:.{digits}f}"
        return f"{mean:.{digits}f} +/- {std:.{digits}f}"

    part = summary_df.set_index("method")
    ordered = [m for m in METHOD_STYLES if m in part.index] + [m for m in part.index if m not in METHOD_STYLES]

    header = ["Method", "N", "AUC_all", "AUC_gt", "FS_Selector", "AUC_AFTER_FS", "Recall_FS", "Hard (seed-avg)"]
    print("\n| " + " | ".join(header) + " |")
    print("| " + " | ".join(":---" for _ in header) + " |")
    for method in ordered:
        row = part.loc[method]
        hard = (
            row["auc_all_mean"] <= threshold
            and row["auc_after_fs_mean"] <= threshold
            and row["auc_gt_all_mean"] >= 0.90
        )
        cells = [
            method,
            fmt(row["dataset_size_n_mean"], row["dataset_size_n_std"], 1),
            fmt(row["auc_all_mean"], row["auc_all_std"]),
            fmt(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
            str(row["fs_selector"]),
            fmt(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
            fmt(row["recall_fs_mean"], row["recall_fs_std"]),
            "Yes" if hard else "No",
        ]
        print("| " + " | ".join(cells) + " |")
    print()


def main() -> None:
    args = _parse_args()
    threshold = args.low_auc_threshold if (args.low_auc_threshold is not None and args.low_auc_threshold >= 0) else 0.70

    output_dir = timestamped_run_dir(Path(args.output_root))
    plot_path = output_dir / "plots" / "madelon_hardening_comparison.png"

    all_rows: list[dict[str, Any]] = []
    all_optimizer_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        print(f"=== seed={seed} (regenerating Madelon dataset with random_state={seed}) ===")
        set_global_seed(seed)
        rows, optimizer_rows = _run_one_seed(seed, args)
        all_rows.extend(rows)
        all_optimizer_rows.extend(optimizer_rows)

    results_df = pd.DataFrame(all_rows)
    summary_df = _summarize(results_df)

    results_csv = output_dir / "madelon_hardening_results_per_seed.csv"
    summary_csv = output_dir / "madelon_hardening_summary_mu_sigma.csv"
    optimizer_csv = output_dir / "madelon_hardening_optimizer_diagnostics.csv"
    summary_json = output_dir / "madelon_hardening_summary.json"

    results_df.to_csv(results_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    pd.DataFrame(all_optimizer_rows).to_csv(optimizer_csv, index=False)
    _plot_madelon_comparison(summary_df, plot_path)

    madelon_config = {
        "n_samples": args.n_samples,
        "n_features": args.n_features,
        "n_informative": args.n_informative,
        "class_sep": args.class_sep,
        "per_seed_regeneration": True,
    }

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": "madelon_hardening_4_1_2_per_seed_regeneration",
                "madelon_config": madelon_config,
                "output_dir": output_dir,
                "plot_path": plot_path,
                "config": vars(args),
                "constraints": {
                    "low_auc_threshold": args.low_auc_threshold,
                    "min_auc_gt": args.min_gt_auc,
                    "min_dataset_size": args.min_dataset_size,
                    "min_minority_ratio": args.min_minority_ratio,
                },
                "results_per_seed": results_df.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
                "optimizers": all_optimizer_rows,
            },
            handle,
            indent=2,
            default=json_default,
        )

    _print_summary_table(summary_df, threshold)

    print("Saved Phase 4.1.2 Madelon hardening artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_per_seed_csv: {results_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- optimizer_csv: {optimizer_csv}")
    print(f"- summary_json: {summary_json}")
    print(f"- plot: {plot_path}")


if __name__ == "__main__":
    main()
