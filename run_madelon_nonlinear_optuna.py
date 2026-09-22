#!/usr/bin/env python3
"""Tune a non-linear, redundancy-free Madelon-like dataset for Report 3.2.2 hardening.

Unlike run_madelon_redundancy_free_optuna.py (which fixes class_sep=1.0 and searches
n_informative freely down to a minimal-GT winner), this script locks the ground-truth
support at exactly 5 active features (n_informative=5, n_redundant=0, n_repeated=0) and
keeps n_clusters_per_class=2 with make_classification's hypercube=True default, so the
5 informative features must jointly determine class membership via which hypercube-vertex
cluster a sample falls near (non-linear feature synergy) rather than via any single
feature's marginal separability. Optuna searches n_samples, n_features, and class_sep only,
scoring each trial on the MEAN baseline (all-feature) ExtraTrees AUC across 3 evaluation
seeds, with a soft target of AUC_all >= 0.75 while requiring the GT-only oracle AUC to stay
>= 0.90 (as close to 1.0 as the search can manage).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd

from generate_madelon_like_dataset import generate_madelon_like_dataset
from src.hardening import (
    LABEL_SIZE,
    LINE_WIDTH,
    MARKER_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
    fit_etree_auc,
    split_pool_test,
    timestamped_run_dir,
)
from src.utils import set_global_seed

N_CLASSES = 2
N_CLUSTERS_PER_CLASS = 2
HYPERCUBE = True  # make_classification's own default; not exposed by generate_madelon_like_dataset, so this is documentation, not a call kwarg.
FLIP_Y = 0.01
N_INFORMATIVE = 5  # Fixed == |GT|, not searched.

N_SAMPLES_MIN, N_SAMPLES_MAX, N_SAMPLES_STEP = 200, 400, 25
N_FEATURES_MIN, N_FEATURES_MAX, N_FEATURES_STEP = 2500, 5000, 500
CLASS_SEP_MIN, CLASS_SEP_MAX = 0.5, 2.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use Optuna to find a non-linear (hypercube, multi-cluster), redundancy-free Madelon-like dataset."
    )
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--min-auc-all", type=float, default=0.75, help="Soft target: mean baseline AUC_all across --eval-seeds.")
    parser.add_argument("--min-auc-gt", type=float, default=0.90, help="Floor: mean GT-oracle AUC across --eval-seeds.")
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42, help="Optuna sampler seed (search-control only).")
    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Dataset/eval seeds each trial is scored on; the objective uses the mean AUC_all/AUC_gt across these.",
    )
    parser.add_argument("--output-root", type=str, default="output/madelon_nonlinear_optuna")
    parser.add_argument(
        "--dataset-output",
        type=str,
        default=None,
        help=(
            "Where to save the winning dataset .npz. If omitted, uses "
            "data/madelon_nonlinear_dataset(n_samples,n_features,class_sep).npz"
        ),
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.trials <= 0:
        raise ValueError("--trials must be > 0.")
    if not (0.5 < args.min_auc_all < 1.0):
        raise ValueError("--min-auc-all must be in (0.5, 1.0).")
    if not (0.5 < args.min_auc_gt <= 1.0):
        raise ValueError("--min-auc-gt must be in (0.5, 1.0].")
    if not 0.0 < args.train_size < 1.0:
        raise ValueError("--train-size must be in (0, 1).")


def _generate_dataset(
    n_samples: int,
    n_features: int,
    class_sep: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return generate_madelon_like_dataset(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=N_INFORMATIVE,
        n_redundant=0,
        n_repeated=0,
        n_classes=N_CLASSES,
        n_clusters_per_class=N_CLUSTERS_PER_CLASS,
        class_sep=class_sep,
        flip_y=FLIP_Y,
        random_state=seed,
    )


def _evaluate_auc(
    X: np.ndarray, y: np.ndarray, gt_indices: np.ndarray, seed: int, train_size: float
) -> tuple[float, float]:
    X_train, X_test, y_train, y_test = split_pool_test(X, y, seed, train_size)
    auc_all = fit_etree_auc(X_train, y_train, X_test, y_test, seed)
    auc_gt = fit_etree_auc(X_train[:, gt_indices], y_train, X_test[:, gt_indices], y_test, seed)
    return auc_all, auc_gt


def _evaluate_config_multi_seed(
    n_samples: int,
    n_features: int,
    class_sep: float,
    eval_seeds: list[int],
    train_size: float,
) -> dict[str, Any]:
    """Regenerate the dataset per eval seed and score AUC_all/AUC_gt on each, mean/std across seeds.

    Every seed gets its own fresh draw (not just a different train/test split of one fixed
    draw), so "consistently in-band across 3 evaluation seeds" reflects genuine sampling
    variability, not just split variability.
    """
    auc_all_per_seed: list[float] = []
    auc_gt_per_seed: list[float] = []
    for eval_seed in eval_seeds:
        X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = _generate_dataset(
            n_samples, n_features, class_sep, eval_seed
        )
        assert redundant_indices.size == 0 and repeated_indices.size == 0
        assert set(gt_indices.tolist()) == set(informative_indices.tolist())
        auc_all, auc_gt = _evaluate_auc(X, y, gt_indices, eval_seed, train_size)
        auc_all_per_seed.append(auc_all)
        auc_gt_per_seed.append(auc_gt)

    auc_all_arr = np.asarray(auc_all_per_seed, dtype=float)
    auc_gt_arr = np.asarray(auc_gt_per_seed, dtype=float)
    return {
        "auc_all_mean": float(auc_all_arr.mean()),
        "auc_all_std": float(auc_all_arr.std()),
        "auc_gt_mean": float(auc_gt_arr.mean()),
        "auc_gt_std": float(auc_gt_arr.std()),
        "auc_all_per_seed": auc_all_per_seed,
        "auc_gt_per_seed": auc_gt_per_seed,
    }


def _objective_score(auc_all_mean: float, auc_gt_mean: float, min_auc_all: float, min_auc_gt: float) -> float:
    """Maximize auc_all_mean, penalized when either the soft AUC_all target or the AUC_gt floor is missed."""
    all_violation = max(min_auc_all - auc_all_mean, 0.0)
    gt_violation = max(min_auc_gt - auc_gt_mean, 0.0)
    return auc_all_mean - 10.0 * all_violation - 10.0 * gt_violation


def _save_dataset(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    gt_indices: np.ndarray,
    informative_indices: np.ndarray,
    *,
    n_samples: int,
    n_features: int,
    class_sep: float,
    seed: int,
) -> None:
    np.savez_compressed(
        path,
        X=X,
        y=y,
        gt_indices=gt_indices,
        informative_indices=informative_indices,
        redundant_indices=np.array([], dtype=np.int64),
        repeated_indices=np.array([], dtype=np.int64),
        active_indices=gt_indices,
        n_samples=np.int64(n_samples),
        n_features=np.int64(n_features),
        n_informative=np.int64(N_INFORMATIVE),
        n_redundant=np.int64(0),
        n_repeated=np.int64(0),
        n_active_features=np.int64(informative_indices.size),
        n_classes=np.int64(N_CLASSES),
        n_clusters_per_class=np.int64(N_CLUSTERS_PER_CLASS),
        hypercube=np.bool_(HYPERCUBE),
        class_sep=np.float64(class_sep),
        flip_y=np.float64(FLIP_Y),
        seed=np.int64(seed),
    )


def _plot_trials(trials: pd.DataFrame, min_auc_all: float, min_auc_gt: float, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        trials["trial"],
        trials["auc_all"],
        marker="o",
        linewidth=LINE_WIDTH,
        markersize=MARKER_SIZE,
        color="tab:blue",
        label="All-feature test AUC (AUC_all)",
    )
    axis.plot(
        trials["trial"],
        trials["auc_gt"],
        marker="^",
        linewidth=LINE_WIDTH,
        markersize=MARKER_SIZE,
        color="tab:red",
        label="GT-only oracle test AUC (AUC_gt)",
    )
    axis.axhline(min_auc_all, color="tab:green", linestyle="--", linewidth=LINE_WIDTH, label="Soft AUC_all target")
    axis.axhline(min_auc_gt, color="tab:orange", linestyle="--", linewidth=LINE_WIDTH, label="AUC_gt floor")
    axis.set_xlabel("Optuna trial", fontsize=LABEL_SIZE, fontweight="bold")
    axis.set_ylabel("AUC", fontsize=LABEL_SIZE, fontweight="bold")
    axis.set_title("Non-linear Madelon (hypercube) easiness tuning", fontsize=TITLE_SIZE, fontweight="bold")
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.tick_params(axis="both", labelsize=TICK_SIZE)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    set_global_seed(args.seed)

    output_dir = timestamped_run_dir(Path(args.output_root))
    trial_rows: list[dict[str, Any]] = []
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        n_samples = trial.suggest_int("n_samples", N_SAMPLES_MIN, N_SAMPLES_MAX, step=N_SAMPLES_STEP)
        n_features = trial.suggest_int("n_features", N_FEATURES_MIN, N_FEATURES_MAX, step=N_FEATURES_STEP)
        class_sep = trial.suggest_float("class_sep", CLASS_SEP_MIN, CLASS_SEP_MAX)

        multi_seed = _evaluate_config_multi_seed(n_samples, n_features, class_sep, args.eval_seeds, args.train_size)
        auc_all_mean = multi_seed["auc_all_mean"]
        auc_gt_mean = multi_seed["auc_gt_mean"]

        score = _objective_score(auc_all_mean, auc_gt_mean, args.min_auc_all, args.min_auc_gt)
        trial_rows.append(
            {
                "trial": trial.number,
                "n_samples": n_samples,
                "n_features": n_features,
                "class_sep": class_sep,
                "auc_all": auc_all_mean,
                "auc_all_std": multi_seed["auc_all_std"],
                "auc_gt": auc_gt_mean,
                "auc_gt_std": multi_seed["auc_gt_std"],
                "auc_all_per_seed": multi_seed["auc_all_per_seed"],
                "auc_gt_per_seed": multi_seed["auc_gt_per_seed"],
                "objective_score": score,
                "meets_target": (auc_all_mean >= args.min_auc_all) and (auc_gt_mean >= args.min_auc_gt),
            }
        )
        return score

    study.optimize(objective, n_trials=args.trials)
    trials = pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)
    qualified = trials.loc[trials["meets_target"]]
    if qualified.empty:
        selected = trials.loc[trials["objective_score"].idxmax()]
        selection_status = (
            f"No trial reached both targets (AUC_all >= {args.min_auc_all} and AUC_gt >= {args.min_auc_gt}); "
            "selected the closest trial by objective score."
        )
    else:
        selected = qualified.sort_values(["auc_all", "auc_gt"], ascending=[False, False]).iloc[0]
        selection_status = (
            "Selected the highest-AUC_all in-band trial meeting both the AUC_all soft target and the AUC_gt floor."
        )

    selected_params = {
        "n_samples": int(selected["n_samples"]),
        "n_features": int(selected["n_features"]),
        "n_informative": N_INFORMATIVE,
        "class_sep": float(selected["class_sep"]),
    }
    X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = _generate_dataset(
        n_samples=selected_params["n_samples"],
        n_features=selected_params["n_features"],
        class_sep=selected_params["class_sep"],
        seed=args.seed,
    )
    assert redundant_indices.size == 0 and repeated_indices.size == 0
    assert set(gt_indices.tolist()) == set(informative_indices.tolist())
    assert gt_indices.size == N_INFORMATIVE

    if args.dataset_output:
        dataset_path = Path(args.dataset_output).expanduser().resolve()
    else:
        dataset_path = (
            Path("data")
            / f"madelon_nonlinear_dataset({selected_params['n_samples']},{selected_params['n_features']},{selected_params['class_sep']:.3f}).npz"
        ).resolve()
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    _save_dataset(
        dataset_path,
        X,
        y,
        gt_indices,
        informative_indices,
        n_samples=selected_params["n_samples"],
        n_features=selected_params["n_features"],
        class_sep=selected_params["class_sep"],
        seed=args.seed,
    )

    trials.to_csv(output_dir / "optuna_trials.csv", index=False)
    _plot_trials(trials, args.min_auc_all, args.min_auc_gt, output_dir / "plots" / "optuna_auc_trials.png")

    summary = {
        "fixed_structure": {
            "n_informative": N_INFORMATIVE,
            "n_redundant": 0,
            "n_repeated": 0,
            "n_classes": N_CLASSES,
            "n_clusters_per_class": N_CLUSTERS_PER_CLASS,
            "hypercube": HYPERCUBE,
            "flip_y": FLIP_Y,
        },
        "searched": {
            "n_samples_range": [N_SAMPLES_MIN, N_SAMPLES_MAX, N_SAMPLES_STEP],
            "n_features_range": [N_FEATURES_MIN, N_FEATURES_MAX, N_FEATURES_STEP],
            "class_sep_range": [CLASS_SEP_MIN, CLASS_SEP_MAX],
        },
        "target": {"min_auc_all": args.min_auc_all, "min_auc_gt": args.min_auc_gt, "eval_seeds": args.eval_seeds},
        "selected_parameters": selected_params,
        "selected_metrics": {
            "auc_all_mean": float(selected["auc_all"]),
            "auc_all_std": float(selected["auc_all_std"]),
            "auc_all_per_seed": selected["auc_all_per_seed"],
            "auc_gt_mean": float(selected["auc_gt"]),
            "auc_gt_std": float(selected["auc_gt_std"]),
            "auc_gt_per_seed": selected["auc_gt_per_seed"],
            "objective_score": float(selected["objective_score"]),
        },
        "gt_size": int(gt_indices.size),
        "selection_status": selection_status,
        "dataset_path": str(dataset_path),
        "study_best_value": float(study.best_value),
        "study_best_parameters": study.best_params,
    }
    (output_dir / "effective_config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
    (output_dir / "best_config.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("Saved non-linear Madelon optuna artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- dataset_path: {dataset_path}")
    print(f"- selected_parameters: {selected_params}")
    print(f"- gt_size (n_informative == n_active_features): {gt_indices.size}")
    print(
        f"- selected auc_all: {selected['auc_all']:.4f} +/- {selected['auc_all_std']:.4f} "
        f"(target soft >= {args.min_auc_all})"
    )
    print(
        f"- selected auc_gt: {selected['auc_gt']:.4f} +/- {selected['auc_gt_std']:.4f} "
        f"(target floor >= {args.min_auc_gt})"
    )
    print(f"- selection_status: {selection_status}")


if __name__ == "__main__":
    main()
