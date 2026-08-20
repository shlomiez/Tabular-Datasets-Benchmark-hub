#!/usr/bin/env python3
"""Tune an easy, redundancy-free Madelon-like dataset for Track 3 hardening.

Unlike run_madelon_easiness_optuna.py (which tunes n_redundant/n_repeated alongside
n_informative), this script fixes n_redundant=0 and n_repeated=0 so the active
feature set is exactly the informative feature set -- eliminating the
auc_gt_all vs auc_gt_info gap caused by redundant/repeated columns. It searches
n_samples, n_features, n_informative, and class_sep for a configuration whose
baseline (all-feature) ExtraTrees AUC clears a hardness-free target (>0.90),
then reports the minimal-n_informative in-band trial as the winner so the
resulting ground-truth support stays as small/clean as possible.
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
FLIP_Y = 0.01


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use Optuna to find an easy, redundancy-free Madelon-like dataset."
    )
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--min-auc", type=float, default=0.90, help="Minimum acceptable baseline AUC_all.")
    parser.add_argument("--min-informative", type=int, default=3)
    parser.add_argument("--max-informative", type=int, default=20)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=str, default="output/madelon_redundancy_free_optuna")
    parser.add_argument(
        "--dataset-output",
        type=str,
        default=None,
        help=(
            "Where to save the winning dataset .npz. If omitted, uses "
            "data/madelon_redundancy_free_dataset(n_samples,n_features,n_informative).npz"
        ),
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.trials <= 0:
        raise ValueError("--trials must be > 0.")
    if not (0.5 < args.min_auc < 1.0):
        raise ValueError("--min-auc must be in (0.5, 1.0).")
    if args.min_informative < 2:
        raise ValueError("--min-informative must be >= 2 (n_classes * n_clusters_per_class <= 2**n_informative).")
    if args.max_informative < args.min_informative:
        raise ValueError("--max-informative must be >= --min-informative.")
    if not 0.0 < args.train_size < 1.0:
        raise ValueError("--train-size must be in (0, 1).")


def _generate_dataset(
    n_samples: int,
    n_features: int,
    n_informative: int,
    class_sep: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return generate_madelon_like_dataset(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=0,
        n_repeated=0,
        n_classes=N_CLASSES,
        n_clusters_per_class=N_CLUSTERS_PER_CLASS,
        class_sep=class_sep,
        flip_y=FLIP_Y,
        random_state=seed,
    )


def _evaluate_auc(X: np.ndarray, y: np.ndarray, seed: int, train_size: float) -> tuple[float, float]:
    X_train, X_test, y_train, y_test = split_pool_test(X, y, seed, train_size)
    return (
        fit_etree_auc(X_train, y_train, X_test, y_test, seed),
        fit_etree_auc(X_train, y_train, X_train, y_train, seed),
    )


def _objective_score(auc_all: float, min_auc: float) -> float:
    violation = max(min_auc - auc_all, 0.0)
    return (1.0 - auc_all) + 10.0 * violation


def _save_dataset(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    gt_indices: np.ndarray,
    informative_indices: np.ndarray,
    *,
    n_samples: int,
    n_features: int,
    n_informative: int,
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
        n_informative=np.int64(n_informative),
        n_redundant=np.int64(0),
        n_repeated=np.int64(0),
        n_active_features=np.int64(informative_indices.size),
        n_classes=np.int64(N_CLASSES),
        n_clusters_per_class=np.int64(N_CLUSTERS_PER_CLASS),
        class_sep=np.float64(class_sep),
        flip_y=np.float64(FLIP_Y),
        seed=np.int64(seed),
    )


def _plot_trials(trials: pd.DataFrame, min_auc: float, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        trials["trial"],
        trials["auc_all"],
        marker="o",
        linewidth=LINE_WIDTH,
        markersize=MARKER_SIZE,
        color="tab:blue",
        label="All-feature test AUC",
    )
    axis.axhline(min_auc, color="tab:green", linestyle="--", linewidth=LINE_WIDTH, label="Minimum target AUC")
    axis.set_xlabel("Optuna trial", fontsize=LABEL_SIZE, fontweight="bold")
    axis.set_ylabel("AUC", fontsize=LABEL_SIZE, fontweight="bold")
    axis.set_title("Redundancy-free Madelon easiness tuning", fontsize=TITLE_SIZE, fontweight="bold")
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
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        n_samples = trial.suggest_int("n_samples", 200, 500, step=50)
        n_features = trial.suggest_int("n_features", 1000, 5000, step=500)
        n_informative = trial.suggest_int("n_informative", args.min_informative, args.max_informative)
        class_sep = trial.suggest_float("class_sep", 0.5, 3.0)

        X, y, gt_indices, informative_indices, _, _ = _generate_dataset(
            n_samples, n_features, n_informative, class_sep, args.seed
        )
        auc_all, auc_train = _evaluate_auc(X, y, args.seed, args.train_size)
        # Sanity check baked into the generator: with n_redundant=n_repeated=0 the
        # active set and the informative set must be identical by construction.
        assert set(gt_indices.tolist()) == set(informative_indices.tolist())

        score = _objective_score(auc_all, args.min_auc)
        trial_rows.append(
            {
                "trial": trial.number,
                "n_samples": n_samples,
                "n_features": n_features,
                "n_informative": n_informative,
                "class_sep": class_sep,
                "auc_all": auc_all,
                "auc_train": auc_train,
                "objective_score": score,
                "meets_target": auc_all >= args.min_auc,
            }
        )
        return score

    study.optimize(objective, n_trials=args.trials)
    trials = pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)
    qualified = trials.loc[trials["meets_target"]]
    if qualified.empty:
        selected = trials.loc[trials["objective_score"].idxmin()]
        selection_status = f"No trial reached AUC_all >= {args.min_auc}; selected the closest trial."
    else:
        selected = qualified.sort_values(
            ["n_informative", "n_features", "auc_all"],
            ascending=[True, True, False],
        ).iloc[0]
        selection_status = "Selected the smallest-GT in-band trial (minimal n_informative meeting the AUC target)."

    selected_params = {
        "n_samples": int(selected["n_samples"]),
        "n_features": int(selected["n_features"]),
        "n_informative": int(selected["n_informative"]),
        "class_sep": float(selected["class_sep"]),
    }
    X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = _generate_dataset(
        **selected_params, seed=args.seed
    )
    assert redundant_indices.size == 0 and repeated_indices.size == 0
    assert set(gt_indices.tolist()) == set(informative_indices.tolist())

    if args.dataset_output:
        dataset_path = Path(args.dataset_output).expanduser().resolve()
    else:
        dataset_path = (
            Path("data")
            / f"madelon_redundancy_free_dataset({selected_params['n_samples']},{selected_params['n_features']},{selected_params['n_informative']}).npz"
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
        n_informative=selected_params["n_informative"],
        class_sep=selected_params["class_sep"],
        seed=args.seed,
    )

    trials.to_csv(output_dir / "optuna_trials.csv", index=False)
    _plot_trials(trials, args.min_auc, output_dir / "plots" / "optuna_auc_trials.png")

    summary = {
        "fixed_structure": {
            "n_redundant": 0,
            "n_repeated": 0,
            "n_classes": N_CLASSES,
            "n_clusters_per_class": N_CLUSTERS_PER_CLASS,
            "flip_y": FLIP_Y,
        },
        "target": {"min_auc": args.min_auc},
        "selected_parameters": selected_params,
        "selected_metrics": {
            "auc_all": float(selected["auc_all"]),
            "auc_train": float(selected["auc_train"]),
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

    print("Saved redundancy-free Madelon optuna artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- dataset_path: {dataset_path}")
    print(f"- selected_parameters: {selected_params}")
    print(f"- gt_size (n_informative == n_active_features): {gt_indices.size}")
    print(f"- selected auc_all: {selected['auc_all']:.4f} (target >= {args.min_auc})")
    print(f"- selection_status: {selection_status}")


if __name__ == "__main__":
    main()
