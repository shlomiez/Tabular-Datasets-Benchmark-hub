#!/usr/bin/env python3
"""Optuna search for an easy, redundancy-free Madelon-like dataset config (two modes).

Merges what used to be two near-identical scripts (run_madelon_redundancy_free_optuna.py
and run_madelon_nonlinear_optuna.py) into one, selected by --mode. Both modes share the
same scaffolding (argparse, set_global_seed, TPESampler harness, a per-trial multi-seed
dataset regeneration loop over --eval-seeds so a config only "qualifies" if it is
consistently easy/in-band across evaluation seeds, trial-plotting, best_config.json /
effective_config.json writing) but search a different subset of dataset-shape dims and
optimize a genuinely different objective:

  redundancy-free -- fixes class_sep=1.0; searches n_samples, n_features, and
      n_informative (--min-informative/--max-informative); objective minimizes
      (1 - auc_all_mean) plus a violation penalty against --min-auc; winner is the
      minimal-n_informative in-band trial (smallest, cleanest ground-truth support).

  nonlinear -- fixes n_informative=5 (n_clusters_per_class=2, hypercube=True, so the 5
      active features must jointly encode class membership rather than marginally);
      searches n_samples, n_features, and class_sep; objective maximizes auc_all_mean
      subject to a soft target (--min-auc-all) and an AUC_gt floor (--min-auc-gt); winner
      is the highest-AUC_all in-band trial.

run_hardening_benchmark.py --track madelon auto-discovers either mode's best_config.json
via --madelon-config.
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
HYPERCUBE = True  # make_classification's own default; not exposed by generate_madelon_like_dataset, so this is documentation, not a call kwarg.

# redundancy-free mode: class_sep fixed, n_informative searched.
RF_CLASS_SEP = 1.0
RF_N_SAMPLES_MIN, RF_N_SAMPLES_MAX, RF_N_SAMPLES_STEP = 200, 3000, 100
RF_N_FEATURES_MIN, RF_N_FEATURES_MAX, RF_N_FEATURES_STEP = 100, 5000, 100

# nonlinear mode: n_informative fixed, class_sep searched.
NL_N_INFORMATIVE = 5
NL_N_SAMPLES_MIN, NL_N_SAMPLES_MAX, NL_N_SAMPLES_STEP = 200, 400, 25
NL_N_FEATURES_MIN, NL_N_FEATURES_MAX, NL_N_FEATURES_STEP = 2500, 5000, 500
NL_CLASS_SEP_MIN, NL_CLASS_SEP_MAX = 0.5, 2.0

DEFAULT_OUTPUT_ROOT = {
    "redundancy-free": "output/madelon_redundancy_free_optuna",
    "nonlinear": "output/madelon_nonlinear_optuna",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use Optuna to find an easy Madelon-like dataset config (redundancy-free or non-linear mode)."
    )
    parser.add_argument("--mode", choices=("redundancy-free", "nonlinear"), required=True)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42, help="Optuna sampler seed (search-control only).")
    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Dataset/eval seeds each trial is scored on; the objective uses the mean AUC(s) across these.",
    )
    parser.add_argument("--output-root", type=str, default=None, help="Default: mode-specific output root.")
    parser.add_argument(
        "--dataset-output",
        type=str,
        default=None,
        help="Where to save the winning dataset .npz. If omitted, uses a mode-specific default name under data/.",
    )

    rf_group = parser.add_argument_group("redundancy-free mode")
    rf_group.add_argument("--min-auc", type=float, default=0.90, help="[redundancy-free] Minimum acceptable mean AUC_all across --eval-seeds.")
    rf_group.add_argument("--min-informative", type=int, default=3)
    rf_group.add_argument("--max-informative", type=int, default=20)

    nl_group = parser.add_argument_group("nonlinear mode")
    nl_group.add_argument("--min-auc-all", type=float, default=0.75, help="[nonlinear] Soft target: mean AUC_all across --eval-seeds.")
    nl_group.add_argument("--min-auc-gt", type=float, default=0.90, help="[nonlinear] Floor: mean GT-oracle AUC across --eval-seeds.")

    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.trials <= 0:
        raise ValueError("--trials must be > 0.")
    if not 0.0 < args.train_size < 1.0:
        raise ValueError("--train-size must be in (0, 1).")
    if args.mode == "redundancy-free":
        if not (0.5 < args.min_auc < 1.0):
            raise ValueError("--min-auc must be in (0.5, 1.0).")
        if args.min_informative < 2:
            raise ValueError("--min-informative must be >= 2 (n_classes * n_clusters_per_class <= 2**n_informative).")
        if args.max_informative < args.min_informative:
            raise ValueError("--max-informative must be >= --min-informative.")
    else:
        if not (0.5 < args.min_auc_all < 1.0):
            raise ValueError("--min-auc-all must be in (0.5, 1.0).")
        if not (0.5 < args.min_auc_gt <= 1.0):
            raise ValueError("--min-auc-gt must be in (0.5, 1.0].")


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
    n_informative: int,
    class_sep: float,
    eval_seeds: list[int],
    train_size: float,
) -> dict[str, Any]:
    """Regenerate the dataset per eval seed and score AUC_all/AUC_gt on each, mean/std across seeds.

    Every seed gets its own fresh draw (not just a different train/test split of one fixed
    draw), so "consistently in-band across 3 evaluation seeds" reflects genuine sampling
    variability, not just split variability. Shared by both modes; redundancy-free mode's
    objective only consumes auc_all_mean, nonlinear mode's consumes both.
    """
    auc_all_per_seed: list[float] = []
    auc_gt_per_seed: list[float] = []
    for eval_seed in eval_seeds:
        X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = _generate_dataset(
            n_samples, n_features, n_informative, class_sep, eval_seed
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


def _objective_score_redundancy_free(auc_all_mean: float, min_auc: float) -> float:
    violation = max(min_auc - auc_all_mean, 0.0)
    return (1.0 - auc_all_mean) + 10.0 * violation


def _objective_score_nonlinear(auc_all_mean: float, auc_gt_mean: float, min_auc_all: float, min_auc_gt: float) -> float:
    """Maximize auc_all_mean, penalized when either the soft AUC_all target or the AUC_gt floor is missed."""
    all_violation = max(min_auc_all - auc_all_mean, 0.0)
    gt_violation = max(min_auc_gt - auc_gt_mean, 0.0)
    return auc_all_mean - 10.0 * all_violation - 10.0 * gt_violation


def _select_winner_redundancy_free(trials: pd.DataFrame, min_auc: float) -> tuple[pd.Series, str]:
    qualified = trials.loc[trials["meets_target"]]
    if qualified.empty:
        selected = trials.loc[trials["objective_score"].idxmin()]
        return selected, f"No trial reached AUC_all >= {min_auc}; selected the closest trial."
    selected = qualified.sort_values(
        ["n_informative", "n_features", "auc_all"],
        ascending=[True, True, False],
    ).iloc[0]
    return selected, "Selected the smallest-GT in-band trial (minimal n_informative meeting the AUC target)."


def _select_winner_nonlinear(trials: pd.DataFrame, min_auc_all: float, min_auc_gt: float) -> tuple[pd.Series, str]:
    qualified = trials.loc[trials["meets_target"]]
    if qualified.empty:
        selected = trials.loc[trials["objective_score"].idxmax()]
        return selected, (
            f"No trial reached both targets (AUC_all >= {min_auc_all} and AUC_gt >= {min_auc_gt}); "
            "selected the closest trial by objective score."
        )
    selected = qualified.sort_values(["auc_all", "auc_gt"], ascending=[False, False]).iloc[0]
    return selected, "Selected the highest-AUC_all in-band trial meeting both the AUC_all soft target and the AUC_gt floor."


def _default_dataset_path(mode: str, selected_params: dict[str, Any]) -> Path:
    if mode == "redundancy-free":
        name = (
            f"madelon_redundancy_free_dataset({selected_params['n_samples']},"
            f"{selected_params['n_features']},{selected_params['n_informative']}).npz"
        )
    else:
        name = (
            f"madelon_nonlinear_dataset({selected_params['n_samples']},"
            f"{selected_params['n_features']},{selected_params['class_sep']:.3f}).npz"
        )
    return (Path("data") / name).resolve()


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
        hypercube=np.bool_(HYPERCUBE),
        class_sep=np.float64(class_sep),
        flip_y=np.float64(FLIP_Y),
        seed=np.int64(seed),
    )


def _plot_trials_redundancy_free(trials: pd.DataFrame, min_auc: float, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        trials["trial"], trials["auc_all"], marker="o", linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color="tab:blue", label="All-feature test AUC",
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


def _plot_trials_nonlinear(trials: pd.DataFrame, min_auc_all: float, min_auc_gt: float, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        trials["trial"], trials["auc_all"], marker="o", linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color="tab:blue", label="All-feature test AUC (AUC_all)",
    )
    axis.plot(
        trials["trial"], trials["auc_gt"], marker="^", linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
        color="tab:red", label="GT-only oracle test AUC (AUC_gt)",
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

    output_root = args.output_root or DEFAULT_OUTPUT_ROOT[args.mode]
    output_dir = timestamped_run_dir(Path(output_root))
    trial_rows: list[dict[str, Any]] = []
    direction = "minimize" if args.mode == "redundancy-free" else "maximize"
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction=direction, sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        if args.mode == "redundancy-free":
            n_samples = trial.suggest_int("n_samples", RF_N_SAMPLES_MIN, RF_N_SAMPLES_MAX, step=RF_N_SAMPLES_STEP)
            n_features = trial.suggest_int("n_features", RF_N_FEATURES_MIN, RF_N_FEATURES_MAX, step=RF_N_FEATURES_STEP)
            n_informative = trial.suggest_int("n_informative", args.min_informative, args.max_informative)
            class_sep = RF_CLASS_SEP

            multi_seed = _evaluate_config_multi_seed(
                n_samples, n_features, n_informative, class_sep, args.eval_seeds, args.train_size
            )
            auc_all_mean = multi_seed["auc_all_mean"]
            score = _objective_score_redundancy_free(auc_all_mean, args.min_auc)
            trial_rows.append(
                {
                    "trial": trial.number,
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "n_informative": n_informative,
                    "auc_all": auc_all_mean,
                    "auc_all_std": multi_seed["auc_all_std"],
                    "auc_all_per_seed": multi_seed["auc_all_per_seed"],
                    "objective_score": score,
                    "meets_target": auc_all_mean >= args.min_auc,
                }
            )
            return score

        n_samples = trial.suggest_int("n_samples", NL_N_SAMPLES_MIN, NL_N_SAMPLES_MAX, step=NL_N_SAMPLES_STEP)
        n_features = trial.suggest_int("n_features", NL_N_FEATURES_MIN, NL_N_FEATURES_MAX, step=NL_N_FEATURES_STEP)
        class_sep = trial.suggest_float("class_sep", NL_CLASS_SEP_MIN, NL_CLASS_SEP_MAX)
        n_informative = NL_N_INFORMATIVE

        multi_seed = _evaluate_config_multi_seed(
            n_samples, n_features, n_informative, class_sep, args.eval_seeds, args.train_size
        )
        auc_all_mean = multi_seed["auc_all_mean"]
        auc_gt_mean = multi_seed["auc_gt_mean"]
        score = _objective_score_nonlinear(auc_all_mean, auc_gt_mean, args.min_auc_all, args.min_auc_gt)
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

    if args.mode == "redundancy-free":
        selected, selection_status = _select_winner_redundancy_free(trials, args.min_auc)
        selected_params = {
            "n_samples": int(selected["n_samples"]),
            "n_features": int(selected["n_features"]),
            "n_informative": int(selected["n_informative"]),
            "class_sep": RF_CLASS_SEP,
        }
    else:
        selected, selection_status = _select_winner_nonlinear(trials, args.min_auc_all, args.min_auc_gt)
        selected_params = {
            "n_samples": int(selected["n_samples"]),
            "n_features": int(selected["n_features"]),
            "n_informative": NL_N_INFORMATIVE,
            "class_sep": float(selected["class_sep"]),
        }

    X, y, gt_indices, informative_indices, redundant_indices, repeated_indices = _generate_dataset(
        n_samples=selected_params["n_samples"],
        n_features=selected_params["n_features"],
        n_informative=selected_params["n_informative"],
        class_sep=selected_params["class_sep"],
        seed=args.seed,
    )
    assert redundant_indices.size == 0 and repeated_indices.size == 0
    assert set(gt_indices.tolist()) == set(informative_indices.tolist())

    dataset_path = (
        Path(args.dataset_output).expanduser().resolve()
        if args.dataset_output
        else _default_dataset_path(args.mode, selected_params)
    )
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
    if args.mode == "redundancy-free":
        _plot_trials_redundancy_free(trials, args.min_auc, output_dir / "plots" / "optuna_auc_trials.png")
        target = {"min_auc": args.min_auc, "eval_seeds": args.eval_seeds}
        searched = {
            "n_samples_range": [RF_N_SAMPLES_MIN, RF_N_SAMPLES_MAX, RF_N_SAMPLES_STEP],
            "n_features_range": [RF_N_FEATURES_MIN, RF_N_FEATURES_MAX, RF_N_FEATURES_STEP],
            "n_informative_range": [args.min_informative, args.max_informative],
        }
        selected_metrics = {
            "auc_all_mean": float(selected["auc_all"]),
            "auc_all_std": float(selected["auc_all_std"]),
            "auc_all_per_seed": selected["auc_all_per_seed"],
            "objective_score": float(selected["objective_score"]),
        }
    else:
        _plot_trials_nonlinear(trials, args.min_auc_all, args.min_auc_gt, output_dir / "plots" / "optuna_auc_trials.png")
        target = {"min_auc_all": args.min_auc_all, "min_auc_gt": args.min_auc_gt, "eval_seeds": args.eval_seeds}
        searched = {
            "n_samples_range": [NL_N_SAMPLES_MIN, NL_N_SAMPLES_MAX, NL_N_SAMPLES_STEP],
            "n_features_range": [NL_N_FEATURES_MIN, NL_N_FEATURES_MAX, NL_N_FEATURES_STEP],
            "class_sep_range": [NL_CLASS_SEP_MIN, NL_CLASS_SEP_MAX],
        }
        selected_metrics = {
            "auc_all_mean": float(selected["auc_all"]),
            "auc_all_std": float(selected["auc_all_std"]),
            "auc_all_per_seed": selected["auc_all_per_seed"],
            "auc_gt_mean": float(selected["auc_gt"]),
            "auc_gt_std": float(selected["auc_gt_std"]),
            "auc_gt_per_seed": selected["auc_gt_per_seed"],
            "objective_score": float(selected["objective_score"]),
        }

    summary = {
        "mode": args.mode,
        "fixed_structure": {
            "n_redundant": 0,
            "n_repeated": 0,
            "n_classes": N_CLASSES,
            "n_clusters_per_class": N_CLUSTERS_PER_CLASS,
            "hypercube": HYPERCUBE,
            "flip_y": FLIP_Y,
            **({"class_sep": RF_CLASS_SEP} if args.mode == "redundancy-free" else {"n_informative": NL_N_INFORMATIVE}),
        },
        "searched": searched,
        "target": target,
        "selected_parameters": selected_params,
        "selected_metrics": selected_metrics,
        "gt_size": int(gt_indices.size),
        "selection_status": selection_status,
        "dataset_path": str(dataset_path),
        "study_best_value": float(study.best_value),
        "study_best_parameters": study.best_params,
    }
    (output_dir / "effective_config.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
    (output_dir / "best_config.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {args.mode} Madelon optuna artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- dataset_path: {dataset_path}")
    print(f"- selected_parameters: {selected_params}")
    print(f"- gt_size (n_informative == n_active_features): {gt_indices.size}")
    print(
        f"- selected auc_all: {selected['auc_all']:.4f} +/- {selected['auc_all_std']:.4f} "
        f"across eval seeds {args.eval_seeds}"
    )
    if args.mode == "nonlinear":
        print(f"- selected auc_gt: {selected['auc_gt']:.4f} +/- {selected['auc_gt_std']:.4f}")
    print(f"- selection_status: {selection_status}")


if __name__ == "__main__":
    main()
