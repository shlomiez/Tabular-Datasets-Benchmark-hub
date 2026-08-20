#!/usr/bin/env python3
"""Multi-seed, multi-track dataset-hardening benchmark (Report 3).

Runs the shared Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm
sample-selection hardening protocol (src/hardening.py, src/peeling.py) across three
non-redundant synthetic tracks:

  spiked  -- sparse spiked-covariance data with 5 latent spikes == 5 active features
             (generate_spiked_covariance.py)
  xor     -- 5-way parity XOR (generate_xor_parity_dataset.py)
  madelon -- redundancy-free Madelon-like data (n_redundant=0, n_repeated=0), using the
             configuration discovered by run_madelon_redundancy_free_optuna.py

For every method, feature selection is scored under two budgets: Scenario A
(k=50, budget-constrained) and Scenario B (k=|GT|, exact signal matching), each
producing precision_fs/recall_fs/f1_fs against the ground-truth support. Each track
is repeated across >=3 seeds and aggregated to mean +/- std.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataclasses import asdict

from generate_madelon_like_dataset import generate_madelon_like_dataset
from generate_spiked_covariance import generate_spiked_covariance_dataset
from generate_xor_parity_dataset import generate_xor_parity_dataset
from src.hardening import (
    LABEL_SIZE,
    LEGEND_SIZE,
    METHOD_STYLES,
    TICK_SIZE,
    TITLE_SIZE,
    HardeningConstraints,
    build_subset_evaluator,
    evaluate_method_rows,
    json_default,
    optimize_genetic_algorithm,
    optimize_simulated_annealing,
    row_is_feasible,
    split_pool_test,
    timestamped_run_dir,
)
from src.peeling import peeling_procedure
from src.utils import set_global_seed

TRACKS = ("spiked", "xor", "madelon")
MADELON_N_CLASSES = 2
MADELON_N_CLUSTERS_PER_CLASS = 2
MADELON_FLIP_Y = 0.01


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the three-track multi-seed dataset-hardening benchmark.")
    parser.add_argument("--track", choices=(*TRACKS, "all"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--fs-k-budget", type=int, default=50, help="Scenario A (budget-constrained) FS size k.")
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

    parser.add_argument("--spiked-n-samples", type=int, default=200)
    parser.add_argument("--spiked-p-features", type=int, default=5000)
    parser.add_argument("--spiked-n-spikes", type=int, default=5)
    parser.add_argument("--spiked-n-active-features", type=int, default=5)
    parser.add_argument("--spiked-snr", type=float, default=2.0)
    parser.add_argument("--spiked-positive-rate", type=float, default=0.5)

    parser.add_argument("--xor-n-samples", type=int, default=200)
    parser.add_argument("--xor-p-features", type=int, default=5000)
    parser.add_argument("--xor-n-active-features", type=int, default=5)

    parser.add_argument(
        "--madelon-config",
        type=str,
        default=None,
        help=(
            "Path to a best_config.json from run_madelon_redundancy_free_optuna.py. "
            "If omitted, auto-discovers the latest output/madelon_redundancy_free_optuna/*/best_config.json."
        ),
    )
    parser.add_argument("--output-root", type=str, default="output/hardening_benchmark")
    return parser.parse_args()


def _resolve_madelon_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.madelon_config:
        config_path = Path(args.madelon_config).expanduser().resolve()
    else:
        candidates = sorted(Path("output/madelon_redundancy_free_optuna").glob("*/best_config.json"))
        if not candidates:
            raise FileNotFoundError(
                "No best_config.json found under output/madelon_redundancy_free_optuna/. "
                "Run run_madelon_redundancy_free_optuna.py first, or pass --madelon-config explicitly."
            )
        config_path = candidates[-1]
    with config_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    return summary["selected_parameters"]


def _load_track_dataset(
    track: str,
    seed: int,
    args: argparse.Namespace,
    madelon_config: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, informative_indices, active_indices) for one track/seed."""
    if track == "spiked":
        X, y, gt_indices = generate_spiked_covariance_dataset(
            n_samples=args.spiked_n_samples,
            p_features=args.spiked_p_features,
            n_spikes=args.spiked_n_spikes,
            n_active_features=args.spiked_n_active_features,
            snr=args.spiked_snr,
            positive_rate=args.spiked_positive_rate,
            random_state=seed,
        )
        return X, y, gt_indices, gt_indices

    if track == "xor":
        X, y, gt_indices = generate_xor_parity_dataset(
            n_samples=args.xor_n_samples,
            p_features=args.xor_p_features,
            n_active_features=args.xor_n_active_features,
            random_state=seed,
        )
        return X, y, gt_indices, gt_indices

    if track == "madelon":
        assert madelon_config is not None
        X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = generate_madelon_like_dataset(
            n_samples=madelon_config["n_samples"],
            n_features=madelon_config["n_features"],
            n_informative=madelon_config["n_informative"],
            n_redundant=0,
            n_repeated=0,
            n_classes=MADELON_N_CLASSES,
            n_clusters_per_class=MADELON_N_CLUSTERS_PER_CLASS,
            class_sep=madelon_config["class_sep"],
            flip_y=MADELON_FLIP_Y,
            random_state=seed,
        )
        assert redundant_indices.size == 0 and repeated_indices.size == 0
        assert set(gt_indices.tolist()) == set(informative_indices.tolist()), (
            "Redundancy-free Madelon config must yield informative_indices == active_indices."
        )
        return X, y, informative_indices, gt_indices

    raise ValueError(f"Unknown track: {track}")


def _run_seed(
    track: str,
    seed: int,
    args: argparse.Namespace,
    madelon_config: dict[str, Any] | None,
    constraints: HardeningConstraints,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    X, y, informative_indices, active_indices = _load_track_dataset(track, seed, args, madelon_config)
    X_pool, X_test, y_pool, y_test = split_pool_test(X, y, seed, args.train_size)

    gt_size = int(active_indices.size)
    fs_scenarios = [("k50", args.fs_k_budget), ("k_gt", gt_size)]

    rows: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []
    base_extra = {"track": track, "seed": seed}

    rows.extend(
        evaluate_method_rows(
            "Baseline",
            X_pool,
            y_pool,
            X_test,
            y_test,
            seed,
            fs_scenarios,
            informative_indices,
            active_indices,
            {**base_extra, "peeling_status": "not_run"},
        )
    )

    X_peeled, y_peeled, peeling_status = peeling_procedure(
        X_train=X_pool,
        y_train=y_pool,
        X_test=X_test,
        y_test=y_test,
        tau=args.tau,
        low_auc_threshold=args.low_auc_threshold,
        random_state=seed,
    )
    rows.extend(
        evaluate_method_rows(
            "Random Peeling",
            X_peeled,
            y_peeled,
            X_test,
            y_test,
            seed,
            fs_scenarios,
            informative_indices,
            active_indices,
            {**base_extra, "peeling_status": peeling_status},
        )
    )

    evaluator = build_subset_evaluator(X_pool, y_pool, X_test, y_test, active_indices, seed, constraints)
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
        X_sub, y_sub = X_pool[selected], y_pool[selected]
        rows.extend(
            evaluate_method_rows(
                result.method,
                X_sub,
                y_sub,
                X_test,
                y_test,
                seed,
                fs_scenarios,
                informative_indices,
                active_indices,
                {
                    **base_extra,
                    "peeling_status": "not_applicable",
                    "optimizer_cost": float(result.best_eval.cost),
                    "optimizer_selected_size": int(result.best_eval.selected_size),
                    "optimizer_total_penalty": float(result.best_eval.total_penalty),
                },
            )
        )
        optimizer_rows.append(
            {
                "track": track,
                "seed": seed,
                "method": result.method,
                "best": asdict(result.best_eval),
                "best_feasible": asdict(result.best_feasible_eval) if result.best_feasible_eval else None,
            }
        )

    return rows, optimizer_rows


def _summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "dataset_size_n",
        "auc_all",
        "fs_k",
        "auc_fs",
        "precision_fs",
        "recall_fs",
        "f1_fs",
        "auc_gt_all",
        "auc_gt_info",
    ]
    grouped = results_df.groupby(["track", "method", "fs_scenario"])
    summary = grouped[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    return summary


def _plot_track_comparison(summary: pd.DataFrame, track: str, output_path: Path) -> None:
    track_summary = summary.loc[summary["track"] == track].copy()
    if track_summary.empty:
        return
    track_summary["method"] = pd.Categorical(
        track_summary["method"], categories=list(METHOD_STYLES.keys()), ordered=True
    )
    scenarios = [("k50", "Scenario A: k=50 (budget)"), ("k_gt", "Scenario B: k=|GT| (exact match)")]
    metrics = [("auc_fs", "AUC after FS"), ("precision_fs", "Precision FS"), ("recall_fs", "Recall FS"), ("f1_fs", "F1 FS")]

    fig, axes = plt.subplots(2, len(metrics), figsize=(6 * len(metrics), 10))
    for row_idx, (scenario_key, scenario_title) in enumerate(scenarios):
        part = track_summary.loc[track_summary["fs_scenario"] == scenario_key].sort_values("method")
        x_positions = np.arange(len(part))
        colors = [METHOD_STYLES.get(m, {"color": "tab:gray"})["color"] for m in part["method"]]
        for col_idx, (metric_key, metric_title) in enumerate(metrics):
            axis = axes[row_idx, col_idx]
            means = part[f"{metric_key}_mean"].to_numpy(dtype=float)
            stds = part[f"{metric_key}_std"].fillna(0.0).to_numpy(dtype=float)
            axis.bar(x_positions, means, yerr=stds, capsize=4, color=colors, alpha=0.85)
            axis.set_title(f"{metric_title}\n({scenario_title})", fontsize=TITLE_SIZE - 2, fontweight="bold")
            axis.set_xticks(x_positions)
            axis.set_xticklabels(part["method"].tolist(), rotation=20, ha="right", fontsize=LEGEND_SIZE)
            axis.set_ylim(0.0, 1.05)
            axis.grid(True, axis="y", alpha=0.3)
            axis.tick_params(axis="both", labelsize=TICK_SIZE)
            for x_pos, mean_value in zip(x_positions, means):
                axis.text(x_pos, mean_value + 0.02, f"{mean_value:.3f}", ha="center", va="bottom", fontsize=LEGEND_SIZE - 1)

    fig.suptitle(f"Track: {track} -- FS budget scenario comparison (mean +/- std across seeds)", fontsize=LABEL_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    tracks = list(TRACKS) if args.track == "all" else [args.track]

    output_dir = timestamped_run_dir(Path(args.output_root))
    constraints = HardeningConstraints(
        max_auc_all=args.low_auc_threshold,
        min_auc_gt=args.min_gt_auc,
        min_dataset_size=args.min_dataset_size,
        min_minority_ratio=args.min_minority_ratio,
    )

    madelon_config = _resolve_madelon_config(args) if "madelon" in tracks else None

    all_rows: list[dict[str, Any]] = []
    all_optimizer_rows: list[dict[str, Any]] = []
    for track in tracks:
        for seed in args.seeds:
            print(f"\n=== Track={track} seed={seed} ===")
            set_global_seed(seed)
            rows, optimizer_rows = _run_seed(track, seed, args, madelon_config, constraints)
            all_rows.extend(rows)
            all_optimizer_rows.extend(optimizer_rows)

    results_df = pd.DataFrame(all_rows)
    results_df["feasible"] = results_df.apply(lambda row: row_is_feasible(row.to_dict(), constraints), axis=1)

    results_csv = output_dir / "hardening_seed_results.csv"
    summary_csv = output_dir / "hardening_summary_mu_sigma.csv"
    optimizer_csv = output_dir / "hardening_optimizer_diagnostics.csv"
    summary_json = output_dir / "hardening_summary.json"

    results_df.to_csv(results_csv, index=False)
    summary_df = _summarize(results_df)
    summary_df.to_csv(summary_csv, index=False)
    pd.DataFrame(all_optimizer_rows).to_csv(optimizer_csv, index=False)

    for track in tracks:
        _plot_track_comparison(summary_df, track, output_dir / "plots" / f"{track}_fs_scenario_comparison.png")

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "tracks": tracks,
                "seeds": args.seeds,
                "config": vars(args),
                "madelon_config": madelon_config,
                "constraints": asdict(constraints),
                "results": results_df.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
            },
            handle,
            indent=2,
            default=json_default,
        )

    print("\nSaved hardening benchmark artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_csv: {results_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- optimizer_csv: {optimizer_csv}")
    print(f"- summary_json: {summary_json}")


if __name__ == "__main__":
    main()
