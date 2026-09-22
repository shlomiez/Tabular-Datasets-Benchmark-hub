#!/usr/bin/env python3
"""Tune an easy, redundancy-free Madelon-like dataset for Track 3 hardening.

Unlike run_madelon_easiness_optuna.py (which tunes n_redundant/n_repeated alongside
n_informative), this script fixes n_redundant=0 and n_repeated=0 so the active
feature set is exactly the informative feature set -- eliminating the
auc_gt_all vs auc_gt_info gap caused by redundant/repeated columns. It searches only
n_samples, n_features, and n_informative for a configuration whose baseline
(all-feature) ExtraTrees AUC clears a hardness-free target (>0.90); class_sep is held
fixed at CLASS_SEP (make_classification's own default, 1.0), not searched, then reports
the minimal-n_informative in-band trial as the winner so the resulting ground-truth
support stays as small/clean as possible.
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
CLASS_SEP = 1.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use Optuna to find an easy, redundancy-free Madelon-like dataset."
    )
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--min-auc", type=float, default=0.90, help="Minimum acceptable mean baseline AUC_all across --eval-seeds.")
    parser.add_argument("--min-informative", type=int, default=3)
    parser.add_argument("--max-informative", type=int, default=20)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42, help="Optuna sampler seed (search-control only).")
    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Dataset/eval seeds each trial is scored on; the objective uses the mean AUC_all across these.",
    )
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
        class_sep=CLASS_SEP,
        flip_y=FLIP_Y,
        random_state=seed,
    )


def _evaluate_auc(X: np.ndarray, y: np.ndarray, seed: int, train_size: float) -> tuple[float, float]:
    X_train, X_test, y_train, y_test = split_pool_test(X, y, seed, train_size)
    return (
        fit_etree_auc(X_train, y_train, X_test, y_test, seed),
        fit_etree_auc(X_train, y_train, X_train, y_train, seed),
    )


def _evaluate_config_multi_seed(
    n_samples: int,
    n_features: int,
    n_informative: int,
    eval_seeds: list[int],
    train_size: float,
) -> dict[str, Any]:
    """Regenerate the dataset per eval seed and score AUC_all on each, mean/std across seeds.

    Mirrors the spiked/xor/madelon hardening tracks: every seed gets its own fresh draw
    (not just a different train/test split of one fixed draw), so "consistently high across
    3 evaluation seeds" reflects genuine sampling variability, not just split variability.
    """
    auc_all_per_seed: list[float] = []
    auc_train_per_seed: list[float] = []
    for eval_seed in eval_seeds:
        X, y, gt_indices, informative_indices, _, _ = _generate_dataset(
            n_samples, n_features, n_informative, eval_seed
        )
        assert set(gt_indices.tolist()) == set(informative_indices.tolist())
        auc_all, auc_train = _evaluate_auc(X, y, eval_seed, train_size)
        auc_all_per_seed.append(auc_all)
        auc_train_per_seed.append(auc_train)

    auc_all_arr = np.asarray(auc_all_per_seed, dtype=float)
    auc_train_arr = np.asarray(auc_train_per_seed, dtype=float)
    return {
        "auc_all_mean": float(auc_all_arr.mean()),
        "auc_all_std": float(auc_all_arr.std()),
        "auc_train_mean": float(auc_train_arr.mean()),
        "auc_train_std": float(auc_train_arr.std()),
        "auc_all_per_seed": auc_all_per_seed,
        "auc_train_per_seed": auc_train_per_seed,
    }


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
        class_sep=np.float64(CLASS_SEP),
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
        n_samples = trial.suggest_int("n_samples", 200, 3000, step=100)
        n_features = trial.suggest_int("n_features", 100, 5000, step=100)
        n_informative = trial.suggest_int("n_informative", args.min_informative, args.max_informative)

        # Scored on the MEAN AUC_all across all --eval-seeds (default 42/43/44), each a
        # fresh dataset draw -- a config only "qualifies" if it is consistently easy, not
        # just easy for one lucky seed. class_sep is fixed at CLASS_SEP, not searched.
        multi_seed = _evaluate_config_multi_seed(
            n_samples, n_features, n_informative, args.eval_seeds, args.train_size
        )
        auc_all_mean = multi_seed["auc_all_mean"]

        score = _objective_score(auc_all_mean, args.min_auc)
        trial_rows.append(
            {
                "trial": trial.number,
                "n_samples": n_samples,
                "n_features": n_features,
                "n_informative": n_informative,
                "auc_all": auc_all_mean,
                "auc_all_std": multi_seed["auc_all_std"],
                "auc_train": multi_seed["auc_train_mean"],
                "auc_train_std": multi_seed["auc_train_std"],
                "auc_all_per_seed": multi_seed["auc_all_per_seed"],
                "objective_score": score,
                "meets_target": auc_all_mean >= args.min_auc,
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
            "class_sep": CLASS_SEP,
        },
        "target": {"min_auc": args.min_auc, "eval_seeds": args.eval_seeds},
        "selected_parameters": selected_params,
        "selected_metrics": {
            "auc_all_mean": float(selected["auc_all"]),
            "auc_all_std": float(selected["auc_all_std"]),
            "auc_all_per_seed": selected["auc_all_per_seed"],
            "auc_train_mean": float(selected["auc_train"]),
            "auc_train_std": float(selected["auc_train_std"]),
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
    print(
        f"- selected auc_all: {selected['auc_all']:.4f} +/- {selected['auc_all_std']:.4f} "
        f"across eval seeds {args.eval_seeds} (target mean >= {args.min_auc})"
    )
    print(f"- selection_status: {selection_status}")


if __name__ == "__main__":
    main()
