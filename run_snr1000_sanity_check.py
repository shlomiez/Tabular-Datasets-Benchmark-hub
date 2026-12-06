#!/usr/bin/env python3
"""Sanity check: Spiked Covariance (Model 1) under a virtually noiseless SNR=1000.

Verifies the fixed local-SNR sigma calibration (generate_spiked_covariance.py,
sigma computed on the active/ground-truth columns only) by confirming that at a
very high SNR the FS algorithms recover the ground-truth support exactly and
AUC_after_FS matches AUC_gt.

N=200 (100 train / 100 test), P=5000, |GT|=5 (no redundancy, n_spikes=n_active),
Scenario B (FS budget = |GT| = 5), seeds 42/43/44, ANOVA/ExtraTrees/LinearSVC.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from generate_spiked_covariance import generate_spiked_covariance_dataset
from src.hardening import (
    evaluate_all_fs_candidates,
    fit_etree_auc,
    json_default,
    split_pool_test,
    timestamped_run_dir,
)
from src.utils import set_global_seed

SNR = 1000.0
SEEDS = [42, 43, 44]
N_SAMPLES = 200
P_FEATURES = 5000
N_SPIKES = 5
N_ACTIVE_FEATURES = 5
POSITIVE_RATE = 0.5
TRAIN_SIZE = 0.5
OUTPUT_ROOT = "output/snr1000_sanity_check"


def main() -> None:
    output_dir = timestamped_run_dir(Path(OUTPUT_ROOT))

    all_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        print(f"=== SNR={SNR:g} seed={seed} ===")
        set_global_seed(seed)
        X, y, gt_indices = generate_spiked_covariance_dataset(
            n_samples=N_SAMPLES,
            p_features=P_FEATURES,
            n_spikes=N_SPIKES,
            n_active_features=N_ACTIVE_FEATURES,
            snr=SNR,
            positive_rate=POSITIVE_RATE,
            random_state=seed,
        )
        X_pool, X_test, y_pool, y_test = split_pool_test(X, y, seed, TRAIN_SIZE)

        auc_all = fit_etree_auc(X_pool, y_pool, X_test, y_test, seed)
        auc_gt = fit_etree_auc(
            X_pool[:, gt_indices], y_pool, X_test[:, gt_indices], y_test, seed
        )

        fs_rows = evaluate_all_fs_candidates(
            X_pool, y_pool, X_test, y_test, seed, k=int(gt_indices.size), gt_indices=gt_indices
        )
        for row in fs_rows:
            row.update({"snr": SNR, "seed": seed, "auc_all": auc_all, "auc_gt": auc_gt})
            all_rows.append(row)

    results_df = pd.DataFrame(all_rows)

    metric_cols = ["auc_all", "auc_gt", "auc_after_fs", "precision_fs", "recall_fs", "f1_fs"]
    summary_df = (
        results_df.groupby("fs_selector")[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_df.columns = [
        f"{a}_{b}" if b else a for a, b in summary_df.columns.to_flat_index()
    ]

    results_csv = output_dir / "snr1000_sanity_seed_results.csv"
    summary_csv = output_dir / "snr1000_sanity_summary_mu_sigma.csv"
    summary_json = output_dir / "snr1000_sanity_summary.json"

    results_df.to_csv(results_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": {
                    "snr": SNR,
                    "seeds": SEEDS,
                    "n_samples": N_SAMPLES,
                    "p_features": P_FEATURES,
                    "n_spikes": N_SPIKES,
                    "n_active_features": N_ACTIVE_FEATURES,
                    "positive_rate": POSITIVE_RATE,
                    "train_size": TRAIN_SIZE,
                },
                "results": results_df.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
            },
            handle,
            indent=2,
            default=json_default,
        )

    print("\n=== Results table (mean +/- SD over seeds 42,43,44) ===")
    print_cols = [
        "fs_selector",
        "auc_all_mean",
        "auc_all_std",
        "auc_after_fs_mean",
        "auc_after_fs_std",
        "precision_fs_mean",
        "precision_fs_std",
        "recall_fs_mean",
        "recall_fs_std",
        "auc_gt_mean",
        "auc_gt_std",
    ]
    pd.set_option("display.width", 200)
    print(summary_df[print_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nSaved SNR=1000 sanity check artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_csv: {results_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- summary_json: {summary_json}")


if __name__ == "__main__":
    main()
