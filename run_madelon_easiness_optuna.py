#!/usr/bin/env python3
"""Tune a moderately easy Madelon-like dataset for later hardening experiments."""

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
from run_snr_impact_experiment import (
    LABEL_SIZE,
    LINE_WIDTH,
    MARKER_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
    _fit_etree_auc,
    _split_pool_test,
    _timestamped_run_dir,
)
from src.utils import set_global_seed


N_CLASSES = 2
N_CLUSTERS_PER_CLASS = 2
CLASS_SEP = 1.0
FLIP_Y = 0.01
MAX_ACTIVE_FEATURES = 50


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use Optuna to find a moderately easy Madelon-like dataset."
    )
    parser.add_argument("--trials", type=int, default=80)
    parser.add_argument("--target-auc", type=float, default=0.92)
    parser.add_argument("--min-auc", type=float, default=0.90)
    parser.add_argument("--max-auc", type=float, default=0.95)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-root",
        type=str,
        default="output/madelon_easiness_optuna",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.trials <= 0:
        raise ValueError("--trials must be > 0.")
    if not (0.5 <= args.min_auc <= args.target_auc <= args.max_auc <= 1.0):
        raise ValueError("Require 0.5 <= min_auc <= target_auc <= max_auc <= 1.0.")
    if not 0.0 < args.train_size < 1.0:
        raise ValueError("--train-size must be in (0, 1).")


def _generate_dataset(
    n_samples: int,
    n_features: int,
    n_informative: int,
    n_redundant: int,
    n_repeated: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return generate_madelon_like_dataset(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=n_repeated,
        n_classes=N_CLASSES,
        n_clusters_per_class=N_CLUSTERS_PER_CLASS,
        class_sep=CLASS_SEP,
        flip_y=FLIP_Y,
        random_state=seed,
    )


def _evaluate_auc(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    train_size: float,
) -> tuple[float, float]:
    X_train, X_test, y_train, y_test = _split_pool_test(X, y, seed, train_size)
    return (
        _fit_etree_auc(X_train, y_train, X_test, y_test, seed),
        _fit_etree_auc(X_train, y_train, X_train, y_train, seed),
    )


def _objective_score(auc_all: float, args: argparse.Namespace) -> float:
    band_violation = max(args.min_auc - auc_all, 0.0) + max(auc_all - args.max_auc, 0.0)
    return abs(auc_all - args.target_auc) + 10.0 * band_violation


def _save_dataset(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    gt_indices: np.ndarray,
    informative_indices: np.ndarray,
    redundant_indices: np.ndarray,
    repeated_indices: np.ndarray,
    *,
    n_samples: int,
    n_features: int,
    n_informative: int,
    n_redundant: int,
    n_repeated: int,
    seed: int,
) -> None:
    active_count = n_informative + n_redundant + n_repeated
    np.savez_compressed(
        path,
        X=X,
        y=y,
        gt_indices=gt_indices,
        informative_indices=informative_indices,
        redundant_indices=redundant_indices,
        repeated_indices=repeated_indices,
        active_indices=gt_indices,
        n_samples=np.int64(n_samples),
        n_features=np.int64(n_features),
        n_informative=np.int64(n_informative),
        n_redundant=np.int64(n_redundant),
        n_repeated=np.int64(n_repeated),
        n_active_features=np.int64(active_count),
        n_classes=np.int64(N_CLASSES),
        n_clusters_per_class=np.int64(N_CLUSTERS_PER_CLASS),
        class_sep=np.float64(CLASS_SEP),
        flip_y=np.float64(FLIP_Y),
        seed=np.int64(seed),
    )


def _plot_trials(trials: pd.DataFrame, args: argparse.Namespace, path: Path) -> None:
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
    axis.axhspan(args.min_auc, args.max_auc, color="tab:green", alpha=0.12, label="Target band")
    axis.axhline(args.target_auc, color="tab:green", linestyle="--", linewidth=LINE_WIDTH, label="Target AUC")
    axis.set_xlabel("Optuna trial", fontsize=LABEL_SIZE, fontweight="bold")
    axis.set_ylabel("AUC", fontsize=LABEL_SIZE, fontweight="bold")
    axis.set_title("Madelon easiness tuning", fontsize=TITLE_SIZE, fontweight="bold")
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.tick_params(axis="both", labelsize=TICK_SIZE)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_optuna_plots(study: optuna.Study, output_dir: Path) -> None:
    from optuna.visualization.matplotlib import (
        plot_optimization_history,
        plot_param_importances,
    )

    optimization_axis = plot_optimization_history(study)
    optimization_axis.set_title("Optuna optimization history", fontsize=TITLE_SIZE, fontweight="bold")
    optimization_axis.set_xlabel("Trial", fontsize=LABEL_SIZE, fontweight="bold")
    optimization_axis.set_ylabel("Objective score", fontsize=LABEL_SIZE, fontweight="bold")
    optimization_axis.grid(True, alpha=0.3)
    optimization_axis.tick_params(axis="both", labelsize=TICK_SIZE)
    optimization_axis.figure.tight_layout()
    optimization_axis.figure.savefig(
        output_dir / "plots" / "optuna_optimization_history.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(optimization_axis.figure)

    importance_axis = plot_param_importances(study)
    importance_axis.set_title("Optuna parameter importances", fontsize=TITLE_SIZE, fontweight="bold")
    importance_axis.set_xlabel("Importance", fontsize=LABEL_SIZE, fontweight="bold")
    importance_axis.tick_params(axis="both", labelsize=TICK_SIZE)
    importance_axis.grid(True, axis="x", alpha=0.3)
    importance_axis.figure.tight_layout()
    importance_axis.figure.savefig(
        output_dir / "plots" / "optuna_parameter_importances.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(importance_axis.figure)


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    set_global_seed(args.seed)

    output_dir = _timestamped_run_dir(Path(args.output_root))
    (output_dir / "datasets").mkdir(exist_ok=True)
    trial_rows: list[dict[str, Any]] = []
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        n_samples = trial.suggest_int("n_samples", 200, 500, step=10)
        n_features = trial.suggest_int("n_features", 1000, 5000, step=100)
        n_informative = trial.suggest_int("n_informative", 2, 30)
        remaining_active = MAX_ACTIVE_FEATURES - n_informative
        n_redundant = trial.suggest_int("n_redundant", 0, min(30, remaining_active))
        n_repeated = trial.suggest_int(
            "n_repeated",
            0,
            min(30, remaining_active - n_redundant),
        )
        X, y, _, _, _, _ = _generate_dataset(
            n_samples,
            n_features,
            n_informative,
            n_redundant,
            n_repeated,
            args.seed,
        )
        auc_all, auc_train = _evaluate_auc(X, y, args.seed, args.train_size)
        score = _objective_score(auc_all, args)
        trial_rows.append(
            {
                "trial": trial.number,
                "n_samples": n_samples,
                "n_features": n_features,
                "n_informative": n_informative,
                "n_redundant": n_redundant,
                "n_repeated": n_repeated,
                "n_active_features": n_informative + n_redundant + n_repeated,
                "auc_all": auc_all,
                "auc_train": auc_train,
                "objective_score": score,
                "in_target_band": args.min_auc <= auc_all <= args.max_auc,
            }
        )
        return score

    study.optimize(objective, n_trials=args.trials)
    trials = pd.DataFrame(trial_rows).sort_values("trial").reset_index(drop=True)
    qualified = trials.loc[trials["in_target_band"]]
    if qualified.empty:
        selected = trials.loc[trials["objective_score"].idxmin()]
        selection_status = "No trial reached the target band; selected the closest trial."
    else:
        selected = qualified.assign(
            target_distance=lambda frame: (frame["auc_all"] - args.target_auc).abs()
        ).sort_values(
            ["target_distance", "n_features", "n_samples"],
            ascending=[True, False, True],
        ).iloc[0]
        selection_status = "Selected the in-band trial closest to the target AUC."

    selected_params = {
        "n_samples": int(selected["n_samples"]),
        "n_features": int(selected["n_features"]),
        "n_informative": int(selected["n_informative"]),
        "n_redundant": int(selected["n_redundant"]),
        "n_repeated": int(selected["n_repeated"]),
    }
    X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = _generate_dataset(
        **selected_params, seed=args.seed
    )
    dataset_path = output_dir / "datasets" / "madelon_easy_optuna_selected.npz"
    _save_dataset(
        dataset_path,
        X,
        y,
        gt_indices,
        informative_indices,
        redundant_indices,
        repeated_indices,
        **selected_params,
        seed=args.seed,
    )

    trials.to_csv(output_dir / "optuna_trials.csv", index=False)
    _plot_trials(trials, args, output_dir / "plots" / "optuna_auc_trials.png")
    _save_optuna_plots(study, output_dir)
    resolved_hyperparameters = {
        "fixed_structure": {
            "n_classes": N_CLASSES,
            "n_clusters_per_class": N_CLUSTERS_PER_CLASS,
            "class_sep": CLASS_SEP,
            "flip_y": FLIP_Y,
            "max_active_features": MAX_ACTIVE_FEATURES,
        },
        "target": {
            "target_auc": args.target_auc,
            "min_auc": args.min_auc,
            "max_auc": args.max_auc,
        },
        "selected_parameters": selected_params,
        "selected_metrics": {
            "auc_all": float(selected["auc_all"]),
            "auc_train": float(selected["auc_train"]),
            "objective_score": float(selected["objective_score"]),
        },
        "selection_status": selection_status,
        "dataset_path": str(dataset_path.resolve()),
    }
    (output_dir / "effective_config.json").write_text(
        json.dumps(vars(args), indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "resolved_hyperparameters.json").write_text(
        json.dumps(resolved_hyperparameters, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "selection_summary.json").write_text(
        json.dumps(
            {
                **resolved_hyperparameters,
                "study_best_value": float(study.best_value),
                "study_best_parameters": study.best_params,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("Completed Madelon Optuna easiness tuning:")
    print(f"- output_dir: {output_dir}")
    print(f"- {selection_status}")
    print(f"- selected auc_all: {float(selected['auc_all']):.4f}")
    print(f"- selected parameters: {selected_params}")
    print(f"- dataset: {dataset_path}")


if __name__ == "__main__":
    main()
