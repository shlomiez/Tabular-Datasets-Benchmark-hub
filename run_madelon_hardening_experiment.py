#!/usr/bin/env python3
"""Run the Madelon-like hardening experiment with redundant-feature analysis.

Uses the shared hardening pipeline core (src/hardening.py): every FS candidate
(ANOVA/ExtraTrees/LinearSVC) is logged per seed via evaluate_method_rows_per_selector,
and the winning selector for each method is the one with the best auc_after_fs
*averaged across seeds* -- the same seed-averaged-winner protocol used by the corrected
spiked-covariance sweep (run_report_3_2_3_snr_local_fix.py), instead of the noisier
per-seed best-of-three that this script used to run independently.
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hardening analysis on a Madelon-like dataset.")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/madelon_like_dataset(200,5000,50).npz",
        help="Path to the Madelon-like .npz dataset.",
    )
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--fs-k", type=int, default=50)
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument(
        "--low-auc-threshold",
        type=float,
        default=None,
        help="Fixed HD/hardness AUC threshold. Default (None): computed adaptively per seed as "
        "min(0.70, round(max(baseline_auc_all, baseline_auc_after_fs) * 0.9, 2)), matching src.peeling's LowT.",
    )
    parser.add_argument("--min-gt-auc", type=float, default=0.90)
    parser.add_argument("--min-dataset-size", type=int, default=50)
    parser.add_argument("--min-minority-ratio", type=float, default=0.40)
    parser.add_argument("--sa-iters", type=int, default=1000)
    parser.add_argument("--sa-temp0", type=float, default=1.0)
    parser.add_argument("--sa-temp-min", type=float, default=1e-3)
    parser.add_argument("--ga-pop-size", type=int, default=50)
    parser.add_argument("--ga-generations", type=int, default=30)
    parser.add_argument("--ga-cxpb", type=float, default=0.8)
    parser.add_argument("--ga-mutpb", type=float, default=None)
    parser.add_argument("--output-root", type=str, default="output/madelon_hardening_experiment")
    return parser.parse_args()


def _load_madelon_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run generate_madelon_dataset.py first.")

    with np.load(path, allow_pickle=False) as npz:
        X = np.asarray(npz["X"])
        y = np.asarray(npz["y"]).reshape(-1)
        active_indices = np.asarray(npz.get("active_indices", npz.get("gt_indices")), dtype=np.int64).reshape(-1)
        informative_indices = np.asarray(
            npz.get("informative_indices", np.arange(min(5, active_indices.size), dtype=np.int64)),
            dtype=np.int64,
        ).reshape(-1)

    return X, y, informative_indices, active_indices


def _tag_row(row: dict[str, Any], constraints: HardeningConstraints) -> dict[str, Any]:
    row["redundancy_gap"] = row["auc_gt_all"] - row["auc_gt_info"]
    row["feasible"] = row_is_feasible(row, constraints)
    return row


def _run_one_seed(
    seed: int,
    X: np.ndarray,
    y: np.ndarray,
    informative_indices: np.ndarray,
    active_indices: np.ndarray,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Baseline/Random Peeling/SA/GA hardening for one seed, logging every FS candidate."""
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
    if low_auc_threshold is None:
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
    """Pick the FS selector whose auc_after_fs is best *on average across seeds* per method,
    mirroring run_report_3_2_3_snr_local_fix.py's seed-averaged-winner protocol so the
    Madelon and spiked-covariance tracks report FS results the same way, rather than the
    noisier per-seed best-of-three.
    """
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
    ordered["method"] = pd.Categorical(
        ordered["method"],
        categories=list(METHOD_STYLES.keys()),
        ordered=True,
    )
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


def main() -> None:
    args = _parse_args()

    data_path = Path(args.data_path).expanduser().resolve()
    output_dir = timestamped_run_dir(Path(args.output_root))
    plot_path = output_dir / "plots" / "madelon_hardening_comparison.png"

    X, y, informative_indices, active_indices = _load_madelon_dataset(data_path)

    all_rows: list[dict[str, Any]] = []
    all_optimizer_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        print(f"=== seed={seed} ===")
        set_global_seed(seed)
        rows, optimizer_rows = _run_one_seed(seed, X, y, informative_indices, active_indices, args)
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

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": "madelon_hardening",
                "data_path": data_path,
                "output_dir": output_dir,
                "plot_path": plot_path,
                "config": vars(args),
                "constraints": {
                    "low_auc_threshold": args.low_auc_threshold,
                    "min_auc_gt": args.min_gt_auc,
                    "min_dataset_size": args.min_dataset_size,
                    "min_minority_ratio": args.min_minority_ratio,
                    "note": "low_auc_threshold is None when resolved adaptively per seed; "
                    "see each row's low_auc_threshold_resolved in results_per_seed.",
                },
                "results_per_seed": results_df.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
                "optimizers": all_optimizer_rows,
            },
            handle,
            indent=2,
            default=json_default,
        )

    print("Saved Madelon hardening artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_per_seed_csv: {results_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- optimizer_csv: {optimizer_csv}")
    print(f"- summary_json: {summary_json}")
    print(f"- plot: {plot_path}")


if __name__ == "__main__":
    main()
