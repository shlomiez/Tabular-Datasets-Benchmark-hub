#!/usr/bin/env python3
"""Multi-seed, multi-track dataset-hardening benchmark (Report 3).

Runs the shared Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm
sample-selection hardening protocol (src/hardening.py, src/peeling.py) across four
non-redundant synthetic tracks:

  spiked  -- sparse spiked-covariance data with 5 latent spikes == 5 active features
             (generate_spiked_covariance.py)
  xor     -- 5-way parity XOR (generate_xor_parity_dataset.py)
  madelon -- redundancy-free Madelon-like data (n_redundant=0, n_repeated=0), using the
             configuration discovered by run_madelon_optuna_search.py (either mode)
  linear  -- plain sparse linear-Gaussian, SNR-controlled (generate_linear_snr_dataset.py)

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

from generate_linear_snr_dataset import generate_linear_snr_dataset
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

TRACKS = ("spiked", "xor", "madelon", "linear")
MADELON_N_CLASSES = 2
MADELON_N_CLUSTERS_PER_CLASS = 2
MADELON_FLIP_Y = 0.01
MADELON_CLASS_SEP = 1.0  # make_classification's own default; not searched in --mode redundancy-free (see run_madelon_optuna_search.py).


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the three-track multi-seed dataset-hardening benchmark.")
    parser.add_argument("--track", nargs="+", choices=(*TRACKS, "all"), default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--fs-k-budget", type=int, default=50, help="Scenario A (budget-constrained) FS size k.")
    parser.add_argument(
        "--scenario-b-only",
        action="store_true",
        help="Drop Scenario A (k50) and only evaluate/report Scenario B (k=|GT|, exact-budget).",
    )
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument(
        "--low-auc-threshold",
        type=float,
        default=None,
        help="Fixed HD/hardness AUC threshold. Default (None): computed adaptively per dataset as "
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

    parser.add_argument("--spiked-n-samples", type=int, default=200)
    parser.add_argument("--spiked-p-features", type=int, default=5000)
    parser.add_argument("--spiked-n-spikes", type=int, default=5)
    parser.add_argument("--spiked-n-active-features", type=int, default=5)
    parser.add_argument("--spiked-snr", type=float, default=2.0, help="Used when --spiked-snr-values is omitted.")
    parser.add_argument(
        "--spiked-snr-values",
        nargs="+",
        type=float,
        default=None,
        help=(
            "If given, sweep the spiked track's hardening pipeline over these SNR values "
            "(one full Baseline/Peeling/SA/GA run per SNR x seed), tagging each row's "
            "'sweep_value' column with its SNR. Omit for a single-SNR run at --spiked-snr."
        ),
    )
    parser.add_argument("--spiked-positive-rate", type=float, default=0.5)

    parser.add_argument("--xor-n-samples", type=int, default=200)
    parser.add_argument("--xor-p-features", type=int, default=5000)
    parser.add_argument("--xor-n-active-features", type=int, default=5)

    parser.add_argument("--linear-n-samples", type=int, default=200)
    parser.add_argument("--linear-p-features", type=int, default=5000)
    parser.add_argument("--linear-n-active-features", type=int, default=5)
    parser.add_argument("--linear-snr", type=float, default=3.0)

    parser.add_argument(
        "--madelon-config",
        type=str,
        default=None,
        help=(
            "Path to a best_config.json from run_madelon_optuna_search.py (either mode). "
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
                "Run run_madelon_optuna_search.py --mode redundancy-free first, or pass --madelon-config explicitly."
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
    snr_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, informative_indices, active_indices) for one track/seed."""
    if track == "spiked":
        X, y, gt_indices = generate_spiked_covariance_dataset(
            n_samples=args.spiked_n_samples,
            p_features=args.spiked_p_features,
            n_spikes=args.spiked_n_spikes,
            n_active_features=args.spiked_n_active_features,
            snr=snr_override if snr_override is not None else args.spiked_snr,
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
            class_sep=madelon_config.get("class_sep", MADELON_CLASS_SEP),
            flip_y=MADELON_FLIP_Y,
            random_state=seed,
        )
        assert redundant_indices.size == 0 and repeated_indices.size == 0
        assert set(gt_indices.tolist()) == set(informative_indices.tolist()), (
            "Redundancy-free Madelon config must yield informative_indices == active_indices."
        )
        return X, y, informative_indices, gt_indices

    if track == "linear":
        X, y, gt_indices = generate_linear_snr_dataset(
            n_samples=args.linear_n_samples,
            p_features=args.linear_p_features,
            n_active_features=args.linear_n_active_features,
            snr=snr_override if snr_override is not None else args.linear_snr,
            random_state=seed,
        )
        return X, y, gt_indices, gt_indices

    raise ValueError(f"Unknown track: {track}")


def _tag_row(row: dict[str, Any], constraints: HardeningConstraints) -> dict[str, Any]:
    row["redundancy_gap"] = row["auc_gt_all"] - row["auc_gt_info"]
    row["feasible"] = row_is_feasible(row, constraints)
    return row


def _run_seed(
    track: str,
    seed: int,
    args: argparse.Namespace,
    madelon_config: dict[str, Any] | None,
    sweep_value: float | str = "single-config",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    snr_override = sweep_value if track == "spiked" and sweep_value != "single-config" else None
    X, y, informative_indices, active_indices = _load_track_dataset(track, seed, args, madelon_config, snr_override)
    X_pool, X_test, y_pool, y_test = split_pool_test(X, y, seed, args.train_size)

    gt_size = int(active_indices.size)
    fs_scenarios = [("k_gt", gt_size)] if args.scenario_b_only else [("k50", args.fs_k_budget), ("k_gt", gt_size)]

    rows: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []
    base_extra = {"track": track, "seed": seed, "sweep_value": sweep_value}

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
        {**base_extra, "peeling_status": "not_run"},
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
        {**base_extra, "peeling_status": peeling_status},
    ):
        row["low_auc_threshold_resolved"] = low_auc_threshold
        rows.append(_tag_row(row, constraints))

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
            {
                **base_extra,
                "peeling_status": "not_applicable",
                "optimizer_cost": float(result.best_eval.cost),
                "optimizer_selected_size": int(result.best_eval.selected_size),
                "optimizer_total_penalty": float(result.best_eval.total_penalty),
            },
        ):
            row["low_auc_threshold_resolved"] = low_auc_threshold
            rows.append(_tag_row(row, constraints))
        optimizer_rows.append(
            {
                "track": track,
                "seed": seed,
                "sweep_value": sweep_value,
                "method": result.method,
                "best": asdict(result.best_eval),
                "best_feasible": asdict(result.best_feasible_eval) if result.best_feasible_eval else None,
            }
        )

    return rows, optimizer_rows


def _summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    """Pick the FS selector whose auc_after_fs is best *on average across seeds* per
    (track, sweep_value, method, fs_scenario), mirroring run_report_3_2_3_snr_local_fix.py's
    seed-averaged-winner protocol so every track reports FS results the same way, rather than
    the noisier per-seed best-of-three.
    """
    group_keys = ["track", "sweep_value", "method", "fs_scenario"]
    shared_cols = ["dataset_size_n", "auc_all", "auc_gt_info", "auc_gt_all", "redundancy_gap"]
    fs_cols = ["fs_k", "auc_after_fs", "precision_fs", "recall_fs", "f1_fs"]

    shared_summary = results_df.groupby(group_keys)[shared_cols].agg(["mean", "std"])
    shared_summary.columns = [f"{col}_{stat}" for col, stat in shared_summary.columns]
    shared_summary = shared_summary.reset_index()

    selector_keys = [*group_keys, "fs_selector"]
    per_selector = results_df.groupby(selector_keys)[fs_cols].agg(["mean", "std"])
    per_selector.columns = [f"{col}_{stat}" for col, stat in per_selector.columns]
    per_selector["n_seeds"] = results_df.groupby(selector_keys).size()
    per_selector = per_selector.reset_index()

    winners = per_selector.loc[per_selector.groupby(group_keys)["auc_after_fs_mean"].idxmax()]

    summary = winners.merge(shared_summary, on=group_keys, how="left")
    method_order = {name: idx for idx, name in enumerate(METHOD_STYLES)}
    summary["_order"] = summary["method"].map(method_order).fillna(len(method_order))
    summary = summary.sort_values(["track", "sweep_value", "_order", "fs_scenario"]).drop(columns="_order").reset_index(drop=True)
    return summary


def _plot_track_comparison(summary: pd.DataFrame, track: str, output_path: Path) -> None:
    track_summary = summary.loc[summary["track"] == track].copy()
    if track_summary.empty:
        return
    track_summary["method"] = pd.Categorical(
        track_summary["method"], categories=list(METHOD_STYLES.keys()), ordered=True
    )
    all_scenarios = [("k50", "Scenario A: k=50 (budget)"), ("k_gt", "Scenario B: k=|GT| (exact match)")]
    present_keys = set(track_summary["fs_scenario"].unique())
    scenarios = [s for s in all_scenarios if s[0] in present_keys]
    metrics = [("auc_after_fs", "AUC after FS"), ("precision_fs", "Precision FS"), ("recall_fs", "Recall FS"), ("f1_fs", "F1 FS")]

    fig, axes = plt.subplots(len(scenarios), len(metrics), figsize=(6 * len(metrics), 5 * len(scenarios)), squeeze=False)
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


def _plot_snr_sweep(summary: pd.DataFrame, track: str, output_path: Path) -> None:
    """Line-plot each method's metrics across the SNR sweep (Scenario B only)."""
    track_summary = summary.loc[(summary["track"] == track) & (summary["fs_scenario"] == "k_gt")].copy()
    if track_summary.empty:
        return
    track_summary["sweep_value"] = pd.to_numeric(track_summary["sweep_value"], errors="coerce")
    metrics = [
        ("auc_all", "AUC_all (baseline, no FS)"),
        ("auc_after_fs", "AUC_AFTER_FS"),
        ("precision_fs", "Precision_FS"),
        ("recall_fs", "Recall_FS"),
        ("f1_fs", "F1_FS"),
    ]
    methods = [m for m in METHOD_STYLES if m in track_summary["method"].unique()]

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    axes = axes[0]
    for col_idx, (metric_key, metric_title) in enumerate(metrics):
        axis = axes[col_idx]
        for method in methods:
            part = track_summary.loc[track_summary["method"] == method].sort_values("sweep_value")
            style = METHOD_STYLES.get(method, {"color": "tab:gray", "marker": "o"})
            means = part[f"{metric_key}_mean"].to_numpy(dtype=float)
            stds = part[f"{metric_key}_std"].fillna(0.0).to_numpy(dtype=float)
            axis.errorbar(
                part["sweep_value"],
                means,
                yerr=stds,
                label=method,
                color=style["color"],
                marker=style["marker"],
                linewidth=3,
                markersize=8,
                capsize=4,
            )
        axis.set_xscale("log")
        axis.set_title(metric_title, fontsize=TITLE_SIZE - 2, fontweight="bold")
        axis.set_xlabel("SNR", fontsize=LABEL_SIZE)
        axis.set_ylim(-0.02, 1.05)
        axis.grid(True, alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)
        axis.legend(fontsize=LEGEND_SIZE - 1)

    fig.suptitle(
        f"Track: {track} -- hardening vs. SNR sweep, Scenario B (k=|GT|) (mean +/- std across seeds)",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    tracks = list(TRACKS) if "all" in args.track else args.track

    output_dir = timestamped_run_dir(Path(args.output_root))

    madelon_config = _resolve_madelon_config(args) if "madelon" in tracks else None

    all_rows: list[dict[str, Any]] = []
    all_optimizer_rows: list[dict[str, Any]] = []
    for track in tracks:
        sweep_values = args.spiked_snr_values if (track == "spiked" and args.spiked_snr_values) else ["single-config"]
        for sweep_value in sweep_values:
            for seed in args.seeds:
                label = f"snr={sweep_value}" if sweep_value != "single-config" else "single-config"
                print(f"\n=== Track={track} {label} seed={seed} ===")
                set_global_seed(seed)
                rows, optimizer_rows = _run_seed(track, seed, args, madelon_config, sweep_value)
                all_rows.extend(rows)
                all_optimizer_rows.extend(optimizer_rows)

    results_df = pd.DataFrame(all_rows)

    results_csv = output_dir / "hardening_seed_results.csv"
    summary_csv = output_dir / "hardening_summary_mu_sigma.csv"
    optimizer_csv = output_dir / "hardening_optimizer_diagnostics.csv"
    summary_json = output_dir / "hardening_summary.json"

    results_df.to_csv(results_csv, index=False)
    summary_df = _summarize(results_df)
    summary_df.to_csv(summary_csv, index=False)
    pd.DataFrame(all_optimizer_rows).to_csv(optimizer_csv, index=False)

    for track in tracks:
        is_swept = track == "spiked" and bool(args.spiked_snr_values) and len(args.spiked_snr_values) > 1
        if is_swept:
            _plot_snr_sweep(summary_df, track, output_dir / "plots" / f"{track}_snr_sweep.png")
        else:
            _plot_track_comparison(summary_df, track, output_dir / "plots" / f"{track}_fs_scenario_comparison.png")

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "tracks": tracks,
                "seeds": args.seeds,
                "config": vars(args),
                "madelon_config": madelon_config,
                "constraints": {
                    "low_auc_threshold": args.low_auc_threshold,
                    "min_auc_gt": args.min_gt_auc,
                    "min_dataset_size": args.min_dataset_size,
                    "min_minority_ratio": args.min_minority_ratio,
                    "note": "low_auc_threshold is None when resolved adaptively per dataset; "
                    "see each row's low_auc_threshold_resolved in results.",
                },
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
