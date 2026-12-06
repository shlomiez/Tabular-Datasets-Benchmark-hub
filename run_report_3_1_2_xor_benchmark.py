#!/usr/bin/env python3
"""Report 3.1.2: Pure-Binary XOR Dimensionality Sweep (Early Stopping) + y_flip Sweep.

Two-phase multi-seed benchmark on the fixed-N=200 (100 train / 100 test), pure-binary
3-way parity XOR track (generate_xor_parity_dataset.py, post Report-3.1.2 bug fix --
every column of X, active and distractor alike, is Bernoulli(0.5) in {0.0, 1.0}, no
continuous Gaussian noise anywhere in the matrix):

Phase 2 -- Dimensionality sweep with early stopping. Sweeps P over
[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120] at a fixed FS budget k=|GT|=3,
scoring ANOVA / ExtraTrees / LinearSVC recovery of the true 3-feature support across
3 seeds per P. Stops the sweep as soon as two consecutive P values both give a mean
Recall (or F1) <= EARLY_STOP_THRESHOLD for every selector, and reports P_max_viable --
the highest swept P where every selector's mean recall exceeds VIABLE_RECALL_THRESHOLD.

Phase 3 -- Discrete y_flip (label-noise) sweep, locked at P=P_max_viable. Sweeps the
label-flip probability p over [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
(0.0 = noiseless signal, 0.5 = pure random noise) across the same 3 seeds, again
scoring all three FS selectors at k=|GT|=3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from generate_xor_parity_dataset import generate_xor_parity_dataset
from run_benchmarks import FS_SELECTOR_STYLES, _split_half_half
from src.hardening import (
    LABEL_SIZE,
    LEGEND_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
    evaluate_all_fs_candidates,
    fit_etree_auc,
    json_default,
    timestamped_run_dir,
)
from src.utils import set_global_seed

EARLY_STOP_THRESHOLD = 0.02
VIABLE_RECALL_THRESHOLD = 0.10


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Report 3.1.2 pure-binary XOR dimensionality + y_flip benchmark.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--n-active-features", type=int, default=3)
    parser.add_argument(
        "--p-values",
        nargs="+",
        type=int,
        default=[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120],
    )
    parser.add_argument(
        "--y-flip-values",
        nargs="+",
        type=float,
        default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
    )
    parser.add_argument("--output-root", type=str, default="output/report_3_1_2_xor_benchmark")
    return parser.parse_args()


def _run_fs_rows(X: np.ndarray, y: np.ndarray, seed: int, k: int, gt_indices: np.ndarray) -> tuple[float, float, list[dict[str, Any]]]:
    X_train, X_test, y_train, y_test = _split_half_half(X, y, seed, X.shape[0])
    auc_all = fit_etree_auc(X_train, y_train, X_test, y_test, seed)
    auc_gt = fit_etree_auc(X_train[:, gt_indices], y_train, X_test[:, gt_indices], y_test, seed)
    fs_rows = evaluate_all_fs_candidates(X_train, y_train, X_test, y_test, seed, k, gt_indices)
    return auc_all, auc_gt, fs_rows


def _run_phase2(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    evaluated_p: list[int] = []
    is_failure_at_p: list[bool] = []
    stop_reason: str | None = None

    for p_features in args.p_values:
        print(f"\n=== Phase 2: P={p_features} ===")
        for seed in args.seeds:
            set_global_seed(seed)
            X, y, gt_indices = generate_xor_parity_dataset(
                n_samples=args.n_samples,
                p_features=p_features,
                n_active_features=args.n_active_features,
                random_state=seed,
            )
            auc_all, auc_gt, fs_rows = _run_fs_rows(X, y, seed, args.n_active_features, gt_indices)
            for fs_row in fs_rows:
                rows.append({"p_features": p_features, "seed": seed, "auc_all": auc_all, "auc_gt": auc_gt, **fs_row})

        this_p_df = pd.DataFrame([r for r in rows if r["p_features"] == p_features])
        per_selector_recall = this_p_df.groupby("fs_selector")["recall_fs"].mean()
        per_selector_f1 = this_p_df.groupby("fs_selector")["f1_fs"].mean()
        all_recall_failed = bool((per_selector_recall <= EARLY_STOP_THRESHOLD).all())
        all_f1_failed = bool((per_selector_f1 <= EARLY_STOP_THRESHOLD).all())
        is_failure = all_recall_failed or all_f1_failed

        evaluated_p.append(p_features)
        is_failure_at_p.append(is_failure)
        print(f"  mean recall per selector: {per_selector_recall.to_dict()}")
        print(f"  mean f1 per selector:     {per_selector_f1.to_dict()}")

        if len(is_failure_at_p) >= 2 and is_failure_at_p[-1] and is_failure_at_p[-2]:
            stop_reason = (
                f"Two consecutive dimensionality increases (P={evaluated_p[-2]}, P={evaluated_p[-1]}) both had "
                f"mean Recall or F1 <= {EARLY_STOP_THRESHOLD} for every FS selector -- stopping the sweep early."
            )
            print(f"  {stop_reason}")
            break

    results_df = pd.DataFrame(rows)

    p_max_viable = None
    for p_features in sorted(results_df["p_features"].unique()):
        per_selector_recall = results_df.loc[results_df["p_features"] == p_features].groupby("fs_selector")["recall_fs"].mean()
        if (per_selector_recall > VIABLE_RECALL_THRESHOLD).all():
            p_max_viable = int(p_features)

    if p_max_viable is None:
        raise ValueError(
            "No swept P achieved mean recall > "
            f"{VIABLE_RECALL_THRESHOLD} for every FS selector -- cannot determine P_max_viable."
        )

    diagnostics = {
        "evaluated_p_values": evaluated_p,
        "early_stop_threshold": EARLY_STOP_THRESHOLD,
        "viable_recall_threshold": VIABLE_RECALL_THRESHOLD,
        "stopped_early": stop_reason is not None,
        "stop_reason": stop_reason,
        "p_max_viable": p_max_viable,
    }
    print(f"\nPhase 2 result: P_max_viable = {p_max_viable}")
    return results_df, diagnostics


def _run_phase3(args: argparse.Namespace, p_max_viable: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for y_flip_prob in args.y_flip_values:
        print(f"\n=== Phase 3: y_flip_prob={y_flip_prob} (P={p_max_viable}) ===")
        for seed in args.seeds:
            set_global_seed(seed)
            X, y, gt_indices = generate_xor_parity_dataset(
                n_samples=args.n_samples,
                p_features=p_max_viable,
                n_active_features=args.n_active_features,
                random_state=seed,
                y_flip_prob=y_flip_prob,
            )
            auc_all, auc_gt, fs_rows = _run_fs_rows(X, y, seed, args.n_active_features, gt_indices)
            for fs_row in fs_rows:
                rows.append({"y_flip_prob": y_flip_prob, "seed": seed, "auc_all": auc_all, "auc_gt": auc_gt, **fs_row})
    return pd.DataFrame(rows)


def _summarize(results_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metric_cols = ["auc_all", "auc_gt", "fs_k", "auc_after_fs", "precision_fs", "recall_fs", "f1_fs"]
    grouped = results_df.groupby(group_cols)
    summary = grouped[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    return summary


def _plot_phase2(summary: pd.DataFrame, p_max_viable: int, output_path: Path) -> None:
    metrics = [
        ("auc_after_fs", "AUC after FS"),
        ("precision_fs", "Precision FS"),
        ("recall_fs", "Recall FS"),
        ("f1_fs", "F1 FS"),
    ]
    baseline = summary.drop_duplicates("p_features")[["p_features", "auc_all_mean", "auc_gt_mean"]].sort_values("p_features")

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    for col_idx, (metric_key, metric_title) in enumerate(metrics):
        axis = axes[0, col_idx]
        for selector_name, style in FS_SELECTOR_STYLES.items():
            part = summary.loc[summary["fs_selector"] == selector_name].sort_values("p_features")
            if part.empty:
                continue
            means = part[f"{metric_key}_mean"].to_numpy(dtype=float)
            stds = part[f"{metric_key}_std"].fillna(0.0).to_numpy(dtype=float)
            axis.errorbar(
                part["p_features"], means, yerr=stds, label=selector_name,
                color=style["color"], marker=style["marker"], linewidth=3, markersize=8, capsize=4,
            )
        if metric_key == "auc_after_fs":
            axis.plot(baseline["p_features"], baseline["auc_all_mean"], label="auc_all (no FS)", color="tab:green", marker="o", linestyle="--", linewidth=3, markersize=8)
            axis.plot(baseline["p_features"], baseline["auc_gt_mean"], label="auc_gt (oracle)", color="black", marker="x", linestyle=":", linewidth=3, markersize=8)
        axis.axvline(p_max_viable, color="gray", linestyle="--", alpha=0.6, label=f"P_max_viable={p_max_viable}")
        axis.set_xscale("log")
        axis.set_title(metric_title, fontsize=TITLE_SIZE - 2, fontweight="bold")
        axis.set_xlabel("P (feature dimensionality)", fontsize=LABEL_SIZE)
        axis.set_ylim(-0.02, 1.05)
        axis.grid(True, alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)
        axis.legend(fontsize=LEGEND_SIZE - 1)

    fig.suptitle("Phase 2: Pure-Binary XOR Dimensionality Sweep with Early Stopping (mean +/- std across seeds)", fontsize=LABEL_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_phase3(summary: pd.DataFrame, p_max_viable: int, output_path: Path) -> None:
    metrics = [
        ("auc_after_fs", "AUC after FS"),
        ("precision_fs", "Precision FS"),
        ("recall_fs", "Recall FS"),
        ("f1_fs", "F1 FS"),
    ]
    baseline = summary.drop_duplicates("y_flip_prob")[["y_flip_prob", "auc_all_mean", "auc_gt_mean"]].sort_values("y_flip_prob")

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    for col_idx, (metric_key, metric_title) in enumerate(metrics):
        axis = axes[0, col_idx]
        for selector_name, style in FS_SELECTOR_STYLES.items():
            part = summary.loc[summary["fs_selector"] == selector_name].sort_values("y_flip_prob")
            if part.empty:
                continue
            means = part[f"{metric_key}_mean"].to_numpy(dtype=float)
            stds = part[f"{metric_key}_std"].fillna(0.0).to_numpy(dtype=float)
            axis.errorbar(
                part["y_flip_prob"], means, yerr=stds, label=selector_name,
                color=style["color"], marker=style["marker"], linewidth=3, markersize=8, capsize=4,
            )
        if metric_key == "auc_after_fs":
            axis.plot(baseline["y_flip_prob"], baseline["auc_all_mean"], label="auc_all (no FS)", color="tab:green", marker="o", linestyle="--", linewidth=3, markersize=8)
            axis.plot(baseline["y_flip_prob"], baseline["auc_gt_mean"], label="auc_gt (oracle)", color="black", marker="x", linestyle=":", linewidth=3, markersize=8)
        axis.set_title(metric_title, fontsize=TITLE_SIZE - 2, fontweight="bold")
        axis.set_xlabel("y_flip probability p", fontsize=LABEL_SIZE)
        axis.set_ylim(-0.02, 1.05)
        axis.grid(True, alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)
        axis.legend(fontsize=LEGEND_SIZE - 1)

    fig.suptitle(f"Phase 3: Discrete y_flip (Label-Noise) Sweep at P_max_viable={p_max_viable} (mean +/- std across seeds)", fontsize=LABEL_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    output_dir = timestamped_run_dir(Path(args.output_root))
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    phase2_results, phase2_diagnostics = _run_phase2(args)
    phase2_summary = _summarize(phase2_results, ["p_features", "fs_selector"])

    p_max_viable = phase2_diagnostics["p_max_viable"]
    phase3_results = _run_phase3(args, p_max_viable)
    phase3_summary = _summarize(phase3_results, ["y_flip_prob", "fs_selector"])

    phase2_results.to_csv(output_dir / "phase2_dimensionality_sweep_seed_results.csv", index=False)
    phase2_summary.to_csv(output_dir / "phase2_dimensionality_sweep_summary_mu_sigma.csv", index=False)
    with (output_dir / "phase2_early_stopping_diagnostics.json").open("w", encoding="utf-8") as handle:
        json.dump(phase2_diagnostics, handle, indent=2, default=json_default)

    phase3_results.to_csv(output_dir / "phase3_yflip_sweep_seed_results.csv", index=False)
    phase3_summary.to_csv(output_dir / "phase3_yflip_sweep_summary_mu_sigma.csv", index=False)

    _plot_phase2(phase2_summary, p_max_viable, plots_dir / "phase2_dimensionality_sweep.png")
    _plot_phase3(phase3_summary, p_max_viable, plots_dir / "phase3_yflip_sweep.png")

    combined_json = output_dir / "report_3_1_2_summary.json"
    with combined_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": vars(args),
                "phase2_diagnostics": phase2_diagnostics,
                "phase2_summary": phase2_summary.to_dict(orient="records"),
                "phase3_summary": phase3_summary.to_dict(orient="records"),
            },
            handle,
            indent=2,
            default=json_default,
        )

    print("\nSaved Report 3.1.2 benchmark artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- P_max_viable: {p_max_viable}")
    print(f"- combined_json: {combined_json}")


if __name__ == "__main__":
    main()
