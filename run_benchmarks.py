#!/usr/bin/env python3
"""Report 3.1: Linear-SNR & XOR-Dimensionality FS Benchmark.

Direct FS-recovery evaluation (no sample-selection hardening this time) on a fixed
N=200 (100 train / 100 test) split, across two clean synthetic tracks:

  snr  -- linear/Gaussian model (generate_linear_snr_dataset.py), swept over SNR
  xor  -- 5-way parity XOR (generate_xor_parity_dataset.py), swept over P (dimensionality)

For every (track, sweep value, seed), we compute auc_all (ExtraTrees on all features),
auc_gt (ExtraTrees on the true 5 active features only), and score all three FS selectors
(ANOVA, ExtraTrees, LinearSVC) under two feature budgets: Scenario A (k=50, budget
constrained) and Scenario B (k=|GT|=n_active_features, exact signal matching). Each
combination is repeated across >=3 seeds and aggregated to mean +/- std.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from generate_linear_snr_dataset import generate_linear_snr_dataset
from generate_xor_parity_dataset import generate_xor_parity_dataset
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

TRACKS = ("snr", "xor")
FS_SELECTOR_STYLES: dict[str, dict[str, str]] = {
    "ANOVA": {"color": "tab:red", "marker": "o"},
    "ExtraTrees": {"color": "tab:blue", "marker": "^"},
    "LinearSVC": {"color": "tab:brown", "marker": "D"},
}
BASELINE_STYLE = {"color": "tab:green", "marker": "o"}
GT_ORACLE_STYLE = {"color": "black", "marker": "x"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Report 3.1 linear-SNR / XOR-dimensionality FS benchmark.")
    parser.add_argument("--track", choices=(*TRACKS, "all"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument(
        "--n-active-features",
        type=int,
        default=5,
        help="|GT| for the snr track (and the xor track's fallback if --xor-n-active-features is omitted).",
    )
    parser.add_argument(
        "--xor-n-active-features",
        type=int,
        default=None,
        help="|GT| (parity order) for the xor track specifically. Defaults to --n-active-features if omitted.",
    )
    parser.add_argument("--fs-k-budget", type=int, default=50, help="Scenario A (budget-constrained) FS size k.")

    parser.add_argument("--snr-p-features", type=int, default=5000)
    parser.add_argument("--snr-values", nargs="+", type=float, default=[5.0, 2.0, 1.0, 0.5, 0.1, 0.01])

    parser.add_argument(
        "--xor-p-values",
        nargs="+",
        type=int,
        default=[10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120],
    )

    parser.add_argument("--output-root", type=str, default="output/report_3_1_benchmark")
    return parser.parse_args()


def _exact_balanced_split(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_train_per_class: int,
    n_test_per_class: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split into exactly n_train_per_class/n_test_per_class samples per class.

    Guarantees an exact N_train=100/N_test=100 split with exactly 50 positives and 50
    negatives in both halves, rather than relying on sklearn's approximate `stratify`.
    Raises ValueError if either class has fewer than n_train_per_class+n_test_per_class
    members (e.g. the XOR track's label is only balanced in expectation, not by
    construction, so a given draw can fall a little short of exactly 100/100).
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    required = n_train_per_class + n_test_per_class
    if pos_idx.size < required or neg_idx.size < required:
        raise ValueError(
            f"Cannot build an exact {n_train_per_class}/{n_test_per_class} balanced split: "
            f"positives={pos_idx.size}, negatives={neg_idx.size}, required>={required} each."
        )
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    train_idx = np.concatenate([pos_idx[:n_train_per_class], neg_idx[:n_train_per_class]])
    test_idx = np.concatenate(
        [
            pos_idx[n_train_per_class : n_train_per_class + n_test_per_class],
            neg_idx[n_train_per_class : n_train_per_class + n_test_per_class],
        ]
    )
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _split_half_half(
    X: np.ndarray, y: np.ndarray, seed: int, n_samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """N_train=N/2/N_test=N/2 split, exactly 50/50-per-class when the label supports it.

    The linear-SNR track's label is exactly balanced by construction (median threshold),
    so the exact-per-class split always succeeds there. The XOR track's label is only
    balanced in expectation (parity of k iid fair bits), so a given draw can land a few
    samples short of an exact split -- fall back to a stratified (not necessarily exact)
    split in that case.
    """
    n_train = n_samples // 2
    n_test = n_samples - n_train
    n_train_per_class = n_train // 2
    n_test_per_class = n_test // 2
    try:
        return _exact_balanced_split(X, y, seed, n_train_per_class, n_test_per_class)
    except ValueError:
        return train_test_split(X, y, train_size=n_train, random_state=seed, stratify=y)


def _load_track_dataset(
    track: str,
    sweep_value: float,
    seed: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if track == "snr":
        return generate_linear_snr_dataset(
            n_samples=args.n_samples,
            p_features=args.snr_p_features,
            n_active_features=args.n_active_features,
            snr=float(sweep_value),
            random_state=seed,
        )
    if track == "xor":
        xor_n_active = args.xor_n_active_features if args.xor_n_active_features is not None else args.n_active_features
        return generate_xor_parity_dataset(
            n_samples=args.n_samples,
            p_features=int(sweep_value),
            n_active_features=xor_n_active,
            random_state=seed,
        )
    raise ValueError(f"Unknown track: {track}")


def _run_combo(
    track: str,
    sweep_value: float,
    seed: int,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    X, y, gt_indices = _load_track_dataset(track, sweep_value, seed, args)
    X_train, X_test, y_train, y_test = _split_half_half(X, y, seed, args.n_samples)

    auc_all = fit_etree_auc(X_train, y_train, X_test, y_test, seed)
    auc_gt = fit_etree_auc(X_train[:, gt_indices], y_train, X_test[:, gt_indices], y_test, seed)

    scenarios = [("k50", args.fs_k_budget), ("k_gt", int(gt_indices.size))]
    rows: list[dict[str, Any]] = []
    for scenario_label, k in scenarios:
        for fs_row in evaluate_all_fs_candidates(X_train, y_train, X_test, y_test, seed, k, gt_indices):
            rows.append(
                {
                    "track": track,
                    "sweep_value": sweep_value,
                    "seed": seed,
                    "fs_scenario": scenario_label,
                    "auc_all": auc_all,
                    "auc_gt": auc_gt,
                    **fs_row,
                }
            )
    return rows


def _summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["auc_all", "auc_gt", "fs_k", "auc_after_fs", "precision_fs", "recall_fs", "f1_fs"]
    grouped = results_df.groupby(["track", "sweep_value", "fs_scenario", "fs_selector"])
    summary = grouped[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    return summary


def _plot_track(summary: pd.DataFrame, track: str, output_path: Path) -> None:
    track_summary = summary.loc[summary["track"] == track].copy()
    if track_summary.empty:
        return

    scenarios = sorted(track_summary["fs_scenario"].unique(), reverse=True)  # k50 before k_gt
    metrics = [
        ("auc_after_fs", "AUC after FS"),
        ("precision_fs", "Precision FS"),
        ("recall_fs", "Recall FS"),
        ("f1_fs", "F1 FS"),
    ]
    x_label = "SNR" if track == "snr" else "P (feature dimensionality)"

    fig, axes = plt.subplots(len(scenarios), len(metrics), figsize=(6 * len(metrics), 5 * len(scenarios)), squeeze=False)
    for row_idx, scenario in enumerate(scenarios):
        part = track_summary.loc[track_summary["fs_scenario"] == scenario]
        if scenario == "k50":
            scenario_title = "Scenario A: k=50 budget"
        else:
            k_value = int(round(part["fs_k_mean"].max()))
            scenario_title = f"Scenario B: k=|GT|={k_value}"
        baseline = part.drop_duplicates("sweep_value")[["sweep_value", "auc_all_mean", "auc_gt_mean"]].sort_values(
            "sweep_value"
        )

        for col_idx, (metric_key, metric_title) in enumerate(metrics):
            axis = axes[row_idx, col_idx]
            for selector_name, style in FS_SELECTOR_STYLES.items():
                selector_part = part.loc[part["fs_selector"] == selector_name].sort_values("sweep_value")
                if selector_part.empty:
                    continue
                means = selector_part[f"{metric_key}_mean"].to_numpy(dtype=float)
                stds = selector_part[f"{metric_key}_std"].fillna(0.0).to_numpy(dtype=float)
                axis.errorbar(
                    selector_part["sweep_value"],
                    means,
                    yerr=stds,
                    label=selector_name,
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=3,
                    markersize=8,
                    capsize=4,
                )
            if metric_key == "auc_after_fs":
                axis.plot(
                    baseline["sweep_value"],
                    baseline["auc_all_mean"],
                    label="auc_all (baseline, no FS)",
                    color=BASELINE_STYLE["color"],
                    marker=BASELINE_STYLE["marker"],
                    linestyle="--",
                    linewidth=3,
                    markersize=8,
                )
                axis.plot(
                    baseline["sweep_value"],
                    baseline["auc_gt_mean"],
                    label="auc_gt (oracle, true 5 features)",
                    color=GT_ORACLE_STYLE["color"],
                    marker=GT_ORACLE_STYLE["marker"],
                    linestyle=":",
                    linewidth=3,
                    markersize=8,
                )

            axis.set_xscale("log")
            axis.set_title(f"{metric_title}\n({scenario_title})", fontsize=TITLE_SIZE - 2, fontweight="bold")
            axis.set_xlabel(x_label, fontsize=LABEL_SIZE)
            axis.set_ylim(-0.02, 1.05)
            axis.grid(True, alpha=0.3)
            axis.tick_params(axis="both", labelsize=TICK_SIZE)
            axis.legend(fontsize=LEGEND_SIZE - 1)

    fig.suptitle(f"Track: {track} -- FS recovery vs. difficulty knob (mean +/- std across seeds)", fontsize=LABEL_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    tracks = list(TRACKS) if args.track == "all" else [args.track]

    output_dir = timestamped_run_dir(Path(args.output_root))

    all_rows: list[dict[str, Any]] = []
    for track in tracks:
        sweep_values = args.snr_values if track == "snr" else args.xor_p_values
        for sweep_value in sweep_values:
            for seed in args.seeds:
                print(f"\n=== track={track} sweep_value={sweep_value} seed={seed} ===")
                set_global_seed(seed)
                all_rows.extend(_run_combo(track, sweep_value, seed, args))

    results_df = pd.DataFrame(all_rows)
    results_csv = output_dir / "report_3_1_seed_results.csv"
    summary_csv = output_dir / "report_3_1_summary_mu_sigma.csv"
    summary_json = output_dir / "report_3_1_summary.json"

    results_df.to_csv(results_csv, index=False)
    summary_df = _summarize(results_df)
    summary_df.to_csv(summary_csv, index=False)

    for track in tracks:
        _plot_track(summary_df, track, output_dir / "plots" / f"{track}_fs_recovery_vs_difficulty.png")

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "tracks": tracks,
                "seeds": args.seeds,
                "config": vars(args),
                "results": results_df.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
            },
            handle,
            indent=2,
            default=json_default,
        )

    print("\nSaved Report 3.1 benchmark artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_csv: {results_csv}")
    print(f"- summary_csv: {summary_csv}")
    print(f"- summary_json: {summary_json}")


if __name__ == "__main__":
    main()
