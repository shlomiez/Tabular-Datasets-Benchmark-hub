#!/usr/bin/env python3
"""SNR sweep for Report 3.2.3 (local-SNR sigma bug fix, spiked-covariance track).

Regenerates spiked-covariance data with generate_spiked_covariance_dataset (now
calibrating sigma on the active/ground-truth columns only -- see
generate_spiked_covariance.py) across a linear-scale SNR sweep, and scores a plain
train/test Baseline (no peeling/SA/GA sample-selection hardening) under the
exact-budget Scenario B (k=|GT|=5) feature-selection scenario using the shared
ANOVA/ExtraTrees/LinearSVC candidates in src/hardening.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from generate_spiked_covariance import generate_spiked_covariance_dataset
from src.hardening import evaluate_method_rows_per_selector, json_default, split_pool_test, timestamped_run_dir
from src.utils import set_global_seed

LINE_WIDTH = 3
MARKER_SIZE = 8
TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
BASELINE_COLOR = "tab:green"
BASELINE_MARKER = "o"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local-SNR-fix spiked-covariance sweep for Report 3.2.3.")
    parser.add_argument("--snr-values", nargs="+", type=float, default=[5.0, 2.0, 1.0, 0.5, 0.1, 0.01])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--p-features", type=int, default=5000)
    parser.add_argument("--n-spikes", type=int, default=5)
    parser.add_argument("--n-active-features", type=int, default=5)
    parser.add_argument("--positive-rate", type=float, default=0.5)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--output-root", type=str, default="output/snr_local_fix_3_2_3")
    return parser.parse_args()


def _summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-selector results, then pick the FS selector whose auc_after_fs is best
    *on average across seeds* (per SNR) -- rather than the noisier per-seed best-of-three.

    results_df has one row per (snr, seed, fs_selector) since evaluate_method_rows_per_selector
    logs all three FS candidates (ANOVA/ExtraTrees/LinearSVC) instead of collapsing to a winner.
    """
    shared_cols = ["auc_all", "auc_gt_all"]
    fs_cols = ["auc_after_fs", "precision_fs", "recall_fs", "f1_fs"]

    shared_summary = (
        results_df.groupby("snr")[shared_cols].agg(["mean", "std"])
    )
    shared_summary.columns = [f"{col}_{stat}" for col, stat in shared_summary.columns]
    shared_summary = shared_summary.reset_index()

    per_selector = results_df.groupby(["snr", "fs_selector"])[fs_cols].agg(["mean", "std"])
    per_selector.columns = [f"{col}_{stat}" for col, stat in per_selector.columns]
    per_selector["n_seeds"] = results_df.groupby(["snr", "fs_selector"]).size()
    per_selector = per_selector.reset_index()

    winners = per_selector.loc[per_selector.groupby("snr")["auc_after_fs_mean"].idxmax()]

    summary = winners.merge(shared_summary, on="snr", how="left")
    summary = summary.sort_values("snr", ascending=False).reset_index(drop=True)
    return summary


def _plot_snr_sweep(summary_df: pd.DataFrame, output_path: Path) -> None:
    """4-panel plot of AUC_all / AUC_gt / AUC_after_FS / Recall_FS vs. SNR (log x-axis)."""
    ordered = summary_df.sort_values("snr")
    metric_specs = (
        ("auc_all", "AUC_all (no FS)"),
        ("auc_gt_all", "AUC_gt (ground truth only)"),
        ("auc_after_fs", "AUC_AFTER_FS"),
        ("recall_fs", "Recall_FS"),
    )

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
    for axis, (metric_key, title) in zip(axes, metric_specs):
        means = ordered[f"{metric_key}_mean"].to_numpy(dtype=float)
        stds = ordered[f"{metric_key}_std"].fillna(0.0).to_numpy(dtype=float)
        axis.errorbar(
            ordered["snr"],
            means,
            yerr=stds,
            color=BASELINE_COLOR,
            marker=BASELINE_MARKER,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            capsize=4,
        )
        axis.set_xscale("log")
        axis.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
        axis.set_xlabel("SNR (linear scale, log axis)", fontsize=LABEL_SIZE)
        axis.set_ylabel("Score", fontsize=LABEL_SIZE)
        axis.set_ylim(-0.02, 1.05)
        axis.axhline(0.5, color="gray", linestyle=":", linewidth=1.5, alpha=0.7)
        axis.grid(True, alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)

    fig.suptitle(
        "Spiked-covariance local-SNR fix: hardness vs. SNR (Scenario B, mean +/- std over 3 seeds)",
        fontsize=LABEL_SIZE,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    output_dir = timestamped_run_dir(Path(args.output_root))

    all_rows: list[dict[str, Any]] = []
    for snr in args.snr_values:
        for seed in args.seeds:
            print(f"=== SNR={snr:g} seed={seed} ===")
            set_global_seed(seed)
            X, y, gt_indices = generate_spiked_covariance_dataset(
                n_samples=args.n_samples,
                p_features=args.p_features,
                n_spikes=args.n_spikes,
                n_active_features=args.n_active_features,
                snr=snr,
                positive_rate=args.positive_rate,
                random_state=seed,
            )
            X_pool, X_test, y_pool, y_test = split_pool_test(X, y, seed, args.train_size)
            rows = evaluate_method_rows_per_selector(
                "Baseline",
                X_pool,
                y_pool,
                X_test,
                y_test,
                seed,
                [("k_gt", int(gt_indices.size))],
                gt_indices,
                gt_indices,
                {"snr": float(snr), "seed": seed},
            )
            all_rows.extend(rows)

    results_df = pd.DataFrame(all_rows)
    summary_df = _summarize(results_df)

    results_csv = output_dir / "snr_local_fix_seed_results.csv"
    summary_csv = output_dir / "snr_local_fix_summary_mu_sigma.csv"
    summary_json = output_dir / "snr_local_fix_summary.json"

    results_df.to_csv(results_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    plot_path = output_dir / "plots" / "snr_local_fix_sweep.png"
    _plot_snr_sweep(summary_df, plot_path)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": vars(args),
                "results": results_df.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
            },
            handle,
            indent=2,
            default=json_default,
        )

    print("\nSaved Report 3.2.3 SNR local-fix sweep artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_csv: {results_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- summary_json: {summary_json}")
    print(f"- plot: {plot_path}")


if __name__ == "__main__":
    main()
