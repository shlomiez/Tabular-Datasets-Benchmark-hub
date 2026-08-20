#!/usr/bin/env python3
"""Run the Madelon-like hardening experiment with redundant-feature analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataclasses import asdict

from run_snr_impact_experiment import (
    LEGEND_SIZE,
    LABEL_SIZE,
    LINE_WIDTH,
    MARKER_SIZE,
    METHOD_STYLES,
    TICK_SIZE,
    TITLE_SIZE,
    HardeningConstraints,
    _build_fs_candidates,
    _build_subset_evaluator,
    _fit_etree_auc,
    _fit_fs_metrics,
    _json_default,
    _optimize_genetic_algorithm,
    _optimize_simulated_annealing,
    _split_pool_test,
    _timestamped_run_dir,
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fs-k", type=int, default=50)
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument("--low-auc-threshold", type=float, default=0.70)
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


def _select_best_fs_subset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    k: int,
) -> tuple[float, np.ndarray, str]:
    if X_train.shape[1] == 0:
        raise ValueError("Cannot evaluate feature selection on an empty feature matrix.")

    k = max(1, min(k, X_train.shape[1]))
    if np.unique(y_train).size < 2 or np.unique(y_test).size < 2:
        return 0.5, np.arange(k, dtype=np.int64), "ANOVA"

    best_auc = -1.0
    best_indices = np.arange(k, dtype=np.int64)
    best_name = "ANOVA"
    for selector_name, indices in _build_fs_candidates(X_train, y_train, seed, k):
        auc_value = _fit_etree_auc(X_train[:, indices], y_train, X_test[:, indices], y_test, seed)
        if auc_value > best_auc:
            best_auc = auc_value
            best_indices = indices
            best_name = selector_name
    return float(best_auc), best_indices, best_name


def _evaluate_method_row(
    method_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    fs_k: int,
    informative_indices: np.ndarray,
    active_indices: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    auc_all = _fit_etree_auc(X_train, y_train, X_test, y_test, seed)
    auc_fs, fs_indices, fs_selector = _select_best_fs_subset(X_train, y_train, X_test, y_test, seed, fs_k)
    f1_fs, recall_fs = _fit_fs_metrics(fs_indices, informative_indices)
    auc_gt_info = _fit_etree_auc(X_train[:, informative_indices], y_train, X_test[:, informative_indices], y_test, seed)
    auc_gt_all = _fit_etree_auc(X_train[:, active_indices], y_train, X_test[:, active_indices], y_test, seed)
    positive_ratio = float(np.mean(y_train == 1)) if y_train.size else 0.0
    row: dict[str, Any] = {
        "method": method_name,
        "dataset_size_n": int(X_train.shape[0]),
        "auc_all": float(auc_all),
        "auc_fs": float(auc_fs),
        "f1_fs": float(f1_fs),
        "recall_fs": float(recall_fs),
        "auc_gt_info": float(auc_gt_info),
        "auc_gt_all": float(auc_gt_all),
        "redundancy_gap": float(auc_gt_all - auc_gt_info),
        "fs_selector": fs_selector,
        "fs_feature_count": int(fs_indices.size),
        "positive_ratio": positive_ratio,
        "minority_ratio": float(min(positive_ratio, 1.0 - positive_ratio)),
    }
    if extra:
        row.update(extra)
    return row


def _row_is_feasible(row: dict[str, Any], constraints: HardeningConstraints) -> bool:
    return bool(
        row["auc_all"] <= constraints.max_auc_all
        and row["auc_gt_all"] >= constraints.min_auc_gt
        and row["dataset_size_n"] >= constraints.min_dataset_size
        and row["minority_ratio"] >= constraints.min_minority_ratio
    )


def _plot_madelon_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    ordered = results_df.copy()
    ordered["method"] = pd.Categorical(
        ordered["method"],
        categories=list(METHOD_STYLES.keys()),
        ordered=True,
    )
    ordered = ordered.sort_values("method")

    fig, axes = plt.subplots(2, 3, figsize=(22, 10))
    metric_specs = (
        ("dataset_size_n", "Dataset size (N)", False),
        ("auc_all", "AUC all features", True),
        ("auc_fs", "AUC after FS", True),
        ("auc_gt_info", "AUC GT informative", True),
        ("auc_gt_all", "AUC GT all active", True),
        ("redundancy_gap", "Redundancy gap", False),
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
    set_global_seed(args.seed)

    data_path = Path(args.data_path).expanduser().resolve()
    output_dir = _timestamped_run_dir(Path(args.output_root))
    plot_path = output_dir / "plots" / "madelon_hardening_comparison.png"
    constraints = HardeningConstraints(
        max_auc_all=args.low_auc_threshold,
        min_auc_gt=args.min_gt_auc,
        min_dataset_size=args.min_dataset_size,
        min_minority_ratio=args.min_minority_ratio,
    )

    X, y, informative_indices, active_indices = _load_madelon_dataset(data_path)
    X_pool, X_test, y_pool, y_test = _split_pool_test(X, y, args.seed, args.train_size)

    rows: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []

    rows.append(
        {
            **(baseline_row := _evaluate_method_row(
            "Baseline",
            X_pool,
            y_pool,
            X_test,
            y_test,
            args.seed,
            args.fs_k,
            informative_indices,
            active_indices,
            {"peeling_status": "not_run"},
        )),
            "feasible": _row_is_feasible(baseline_row, constraints),
        }
    )

    X_peeled, y_peeled, peeling_status = peeling_procedure(
        X_train=X_pool,
        y_train=y_pool,
        X_test=X_test,
        y_test=y_test,
        tau=args.tau,
        low_auc_threshold=args.low_auc_threshold,
        random_state=args.seed,
    )
    rows.append(
        {
            **(peeling_row := _evaluate_method_row(
            "Random Peeling",
            X_peeled,
            y_peeled,
            X_test,
            y_test,
            args.seed,
            args.fs_k,
            informative_indices,
            active_indices,
            {"peeling_status": peeling_status},
        )),
            "feasible": _row_is_feasible(peeling_row, constraints),
        }
    )

    evaluator = _build_subset_evaluator(
        X_pool,
        y_pool,
        X_test,
        y_test,
        active_indices,
        args.seed,
        constraints,
    )
    sa_result = _optimize_simulated_annealing(
        evaluate_subset=evaluator,
        n_pool=X_pool.shape[0],
        rng=np.random.default_rng(args.seed),
        iters=args.sa_iters,
        temp0=args.sa_temp0,
        temp_min=args.sa_temp_min,
    )
    ga_result = _optimize_genetic_algorithm(
        evaluate_subset=evaluator,
        n_pool=X_pool.shape[0],
        rng=np.random.default_rng(args.seed + 1),
        pop_size=args.ga_pop_size,
        generations=args.ga_generations,
        cxpb=args.ga_cxpb,
        mutpb=args.ga_mutpb,
    )

    for result in (sa_result, ga_result):
        selected = np.flatnonzero(np.asarray(result.best_w, dtype=np.uint8))
        X_sub = X_pool[selected]
        y_sub = y_pool[selected]
        rows.append(
            _evaluate_method_row(
                result.method,
                X_sub,
                y_sub,
                X_test,
                y_test,
                args.seed,
                args.fs_k,
                informative_indices,
                active_indices,
                {
                    "peeling_status": "not_applicable",
                    "feasible": bool(result.best_eval.is_feasible),
                    "optimizer_cost": float(result.best_eval.cost),
                    "optimizer_selected_size": int(result.best_eval.selected_size),
                    "optimizer_total_penalty": float(result.best_eval.total_penalty),
                    "optimizer_hardness_penalty": float(result.best_eval.hardness_penalty),
                    "optimizer_size_penalty": float(result.best_eval.size_penalty),
                    "optimizer_balance_penalty": float(result.best_eval.balance_penalty),
                    "optimizer_gt_penalty": float(result.best_eval.gt_penalty),
                },
            )
        )
        optimizer_rows.append(
            {
                "method": result.method,
                "best": asdict(result.best_eval),
                "best_feasible": asdict(result.best_feasible_eval) if result.best_feasible_eval else None,
            }
        )

    results_df = pd.DataFrame(rows)
    results_csv = output_dir / "madelon_hardening_results.csv"
    optimizer_csv = output_dir / "madelon_hardening_optimizer_diagnostics.csv"
    summary_json = output_dir / "madelon_hardening_summary.json"

    results_df.to_csv(results_csv, index=False)
    pd.DataFrame(
        [
            {
                "method": item["method"],
                "best": item["best"],
                "best_feasible": item["best_feasible"],
            }
            for item in optimizer_rows
        ]
    ).to_csv(optimizer_csv, index=False)
    _plot_madelon_comparison(results_df, plot_path)

    import json

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": "madelon_hardening",
                "data_path": data_path,
                "output_dir": output_dir,
                "plot_path": plot_path,
                "config": vars(args),
                "constraints": {
                    "max_auc_all": constraints.max_auc_all,
                    "min_auc_gt": constraints.min_auc_gt,
                    "min_dataset_size": constraints.min_dataset_size,
                    "min_minority_ratio": constraints.min_minority_ratio,
                },
                "results": results_df.to_dict(orient="records"),
                "optimizers": [
                    {
                        "method": item["method"],
                        "best": item["best"],
                        "best_feasible": item["best_feasible"],
                    }
                    for item in optimizer_rows
                ],
            },
            handle,
            indent=2,
            default=_json_default,
        )

    print("Saved Madelon hardening artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_csv: {results_csv}")
    print(f"- optimizer_csv: {optimizer_csv}")
    print(f"- summary_json: {summary_json}")
    print(f"- plot: {plot_path}")


if __name__ == "__main__":
    main()
