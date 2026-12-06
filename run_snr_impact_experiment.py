#!/usr/bin/env python3
"""Run the SNR impact hardening experiment on spiked covariance datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from tqdm import tqdm

from generate_spiked_covariance import generate_spiked_covariance_dataset
from src.model_training import compute_auc
from src.peeling import peeling_procedure
from src.utils import ensure_dir, set_global_seed

LINE_WIDTH = 3
MARKER_SIZE = 8
TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11
METHOD_STYLES: dict[str, dict[str, str]] = {
    "Baseline": {"color": "tab:green", "marker": "o"},
    "Random Peeling": {"color": "tab:purple", "marker": "D"},
    "Simulated Annealing": {"color": "tab:orange", "marker": "s"},
    "Genetic Algorithm": {"color": "tab:blue", "marker": "^"},
}


@dataclass(frozen=True)
class HardeningConstraints:
    max_auc_all: float
    min_auc_gt: float
    min_dataset_size: int
    min_minority_ratio: float


@dataclass
class EvalResult:
    cost: float
    auc_all: float
    auc_gt: float
    hardness_penalty: float
    size_penalty: float
    balance_penalty: float
    gt_penalty: float
    selected_size: int
    positive_ratio: float
    minority_ratio: float

    @property
    def total_penalty(self) -> float:
        return self.hardness_penalty + self.size_penalty + self.balance_penalty + self.gt_penalty

    @property
    def is_feasible(self) -> bool:
        return self.total_penalty == 0.0


@dataclass
class OptimizerResult:
    method: str
    best_w: np.ndarray
    best_eval: EvalResult
    best_feasible_w: np.ndarray | None
    best_feasible_eval: EvalResult | None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hardening robustness as SNR decreases.")
    parser.add_argument("--snr-values", nargs="+", type=float, default=[2.0, 1.5, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01])
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--p-features", type=int, default=5000)
    parser.add_argument("--n-spikes", type=int, default=3)
    parser.add_argument("--n-active-features", type=int, default=50)
    parser.add_argument("--positive-rate", type=float, default=0.5)
    parser.add_argument("--train-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fs-k", type=int, default=50)
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument("--low-auc-threshold", type=float, default=0.70)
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
    parser.add_argument(
        "--reference-results",
        type=str,
        default=None,
        help="Existing SNR results CSV to include when extending a prior comparison.",
    )
    parser.add_argument("--output-root", type=str, default="output/snr_impact_experiment")
    return parser.parse_args()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _timestamped_run_dir(output_root: Path) -> Path:
    output_root = ensure_dir(output_root.expanduser().resolve())
    run_dir = ensure_dir(output_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    ensure_dir(run_dir / "plots")
    return run_dir


def _split_pool_test(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    train_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        return train_test_split(X, y, train_size=train_size, random_state=seed, stratify=y)
    except ValueError:
        return train_test_split(X, y, train_size=train_size, random_state=seed, stratify=None)


def _fit_etree_auc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int,
) -> float:
    if X_train.shape[0] < 2 or X_train.shape[1] == 0:
        return 0.5
    if np.unique(y_train).size < 2 or np.unique(y_eval).size < 2:
        return 0.5

    model = ExtraTreesClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return float(compute_auc(y_eval, model.predict_proba(X_eval)))


def _fit_fs_metrics(
    fs_indices: np.ndarray,
    gt_indices: np.ndarray,
) -> tuple[float, float]:
    """Compute F1 and recall for feature selection quality (comparing selected features to ground-truth).
    
    These metrics measure how well a feature-selection method recovers the ground-truth
    informative features.
    
    F1 = TP / (TP + 0.5(FP + FN))  [uses average-recall weighting]
    Recall = TP / (TP + FN)
    
    where:
        TP = number of selected features in ground-truth set
        FP = number of selected features NOT in ground-truth set
        FN = number of ground-truth features NOT selected
    """
    fs_set = set(fs_indices)
    gt_set = set(gt_indices)
    
    tp = len(fs_set & gt_set)
    fp = len(fs_set - gt_set)
    fn = len(gt_set - fs_set)
    
    # F1 with average-recall weighting
    f1 = tp / (tp + 0.5 * (fp + fn)) if (tp + 0.5 * (fp + fn)) > 0 else 0.0
    # Recall
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return float(f1), float(recall)


def _build_fs_candidates(X_train: np.ndarray, y_train: np.ndarray, seed: int, k: int) -> list[tuple[str, np.ndarray]]:
    anova_selector = SelectKBest(score_func=f_classif, k=k)
    anova_selector.fit(X_train, y_train)

    etree_selector = SelectFromModel(
        estimator=ExtraTreesClassifier(
            n_estimators=200,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        ),
        threshold=-np.inf,
        max_features=k,
    )
    etree_selector.fit(X_train, y_train)

    svc_selector = SelectFromModel(
        estimator=LinearSVC(penalty="l1", dual=False, random_state=seed, max_iter=50000),
        threshold=-np.inf,
        max_features=k,
    )
    svc_selector.fit(X_train, y_train)

    def _coerce(indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices.size == 0:
            return np.arange(k, dtype=np.int64)
        return np.unique(indices)

    return [
        ("ANOVA", _coerce(anova_selector.get_support(indices=True))),
        ("ExtraTrees", _coerce(etree_selector.get_support(indices=True))),
        ("LinearSVC", _coerce(svc_selector.get_support(indices=True))),
    ]


def _select_best_fs_subset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    k: int,
) -> tuple[float, np.ndarray, str]:
    if X_train.shape[1] == 0:
        raise ValueError("Cannot evaluate feature selection on an empty feature matrix.")

    k = max(1, min(k, X_train.shape[1]))
    if np.unique(y_train).size < 2 or np.unique(y_test).size < 2:
        return 0.5, np.arange(k, dtype=np.int64), "ANOVA"

    best_auc = -1.0
    best_indices = np.arange(k, dtype=np.int64)
    best_name = "ANOVA"
    for selector_name, indices in _build_fs_candidates(X_train, y_train, seed, k):
        auc_value = _fit_etree_auc(X_train[:, indices], y_train, X_test[:, indices], y_test, seed)
        if auc_value > best_auc:
            best_auc = auc_value
            best_indices = indices
            best_name = selector_name
    return float(best_auc), best_indices, best_name


def _evaluate_method_row(
    method_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    fs_k: int,
    gt_indices: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    auc_all = _fit_etree_auc(X_train, y_train, X_test, y_test, seed)
    auc_fs, fs_indices, fs_selector = _select_best_fs_subset(X_train, y_train, X_test, y_test, seed, fs_k)
    f1_fs, recall_fs = _fit_fs_metrics(fs_indices, gt_indices)
    positive_ratio = float(np.mean(y_train == 1)) if y_train.size else 0.0
    row: dict[str, Any] = {
        "method": method_name,
        "dataset_size_n": int(X_train.shape[0]),
        "auc_all": float(auc_all),
        "auc_fs": float(auc_fs),
        "f1_fs": float(f1_fs),
        "recall_fs": float(recall_fs),
        "auc_gt": float(_fit_etree_auc(X_train[:, gt_indices], y_train, X_test[:, gt_indices], y_test, seed)),
        "fs_selector": fs_selector,
        "fs_feature_count": int(fs_indices.size),
        "positive_ratio": positive_ratio,
        "minority_ratio": float(min(positive_ratio, 1.0 - positive_ratio)),
    }
    if extra:
        row.update(extra)
    return row


def _row_is_feasible(row: dict[str, Any], constraints: HardeningConstraints) -> bool:
    return bool(
        row["auc_all"] <= constraints.max_auc_all
        and row["auc_gt"] >= constraints.min_auc_gt
        and row["dataset_size_n"] >= constraints.min_dataset_size
        and row["minority_ratio"] >= constraints.min_minority_ratio
    )


def _build_subset_evaluator(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    gt_indices: np.ndarray,
    seed: int,
    constraints: HardeningConstraints,
):
    cache: dict[bytes, EvalResult] = {}
    penalty_multiplier = 1000.0

    def evaluate_subset(w: np.ndarray) -> EvalResult:
        w = np.asarray(w, dtype=np.uint8)
        cache_key = w.tobytes()
        if cache_key in cache:
            return cache[cache_key]

        selected = np.flatnonzero(w)
        selected_size = int(selected.size)
        if selected_size == 0:
            result = EvalResult(
                cost=5.0 * penalty_multiplier,
                auc_all=0.5,
                auc_gt=0.5,
                hardness_penalty=0.0,
                size_penalty=penalty_multiplier * float(constraints.min_dataset_size),
                balance_penalty=penalty_multiplier * constraints.min_minority_ratio,
                gt_penalty=penalty_multiplier * constraints.min_auc_gt,
                selected_size=0,
                positive_ratio=0.0,
                minority_ratio=0.0,
            )
            cache[cache_key] = result
            return result

        X_sub = X_pool[selected]
        y_sub = y_pool[selected]
        positive_ratio = float(np.mean(y_sub == 1))
        minority_ratio = float(min(positive_ratio, 1.0 - positive_ratio))
        auc_all = _fit_etree_auc(X_sub, y_sub, X_test, y_test, seed)
        auc_gt = _fit_etree_auc(X_sub[:, gt_indices], y_sub, X_test[:, gt_indices], y_test, seed)

        hardness_penalty = penalty_multiplier * max(0.0, auc_all - constraints.max_auc_all)
        gt_penalty = penalty_multiplier * max(0.0, constraints.min_auc_gt - auc_gt)
        size_penalty = penalty_multiplier * max(0.0, float(constraints.min_dataset_size - selected_size))
        balance_penalty = penalty_multiplier * max(0.0, constraints.min_minority_ratio - minority_ratio)
        cost = float(selected_size) + hardness_penalty + gt_penalty + size_penalty + balance_penalty

        result = EvalResult(
            cost=float(cost),
            auc_all=float(auc_all),
            auc_gt=float(auc_gt),
            hardness_penalty=float(hardness_penalty),
            size_penalty=float(size_penalty),
            balance_penalty=float(balance_penalty),
            gt_penalty=float(gt_penalty),
            selected_size=selected_size,
            positive_ratio=positive_ratio,
            minority_ratio=minority_ratio,
        )
        cache[cache_key] = result
        return result

    return evaluate_subset


def _optimize_simulated_annealing(
    evaluate_subset,
    n_pool: int,
    rng: np.random.Generator,
    iters: int,
    temp0: float,
    temp_min: float,
) -> OptimizerResult:
    current_w = np.ones(n_pool, dtype=np.uint8)
    current_eval = evaluate_subset(current_w)
    best_w = current_w.copy()
    best_eval = current_eval
    best_feasible_w = current_w.copy() if current_eval.is_feasible else None
    best_feasible_eval = current_eval if current_eval.is_feasible else None

    for idx in tqdm(range(iters), desc="Simulated Annealing", unit="iter"):
        frac = idx / max(1, iters - 1)
        temperature = temp0 * ((temp_min / temp0) ** frac)
        temperature = max(temperature, 1e-12)

        candidate_w = current_w.copy()
        n_flip = int(rng.integers(1, 4))
        flip_idx = rng.choice(n_pool, size=n_flip, replace=False)
        candidate_w[flip_idx] = 1 - candidate_w[flip_idx]
        candidate_eval = evaluate_subset(candidate_w)
        delta = candidate_eval.cost - current_eval.cost

        if delta <= 0.0 or rng.random() < math.exp(-delta / temperature):
            current_w = candidate_w
            current_eval = candidate_eval

        if candidate_eval.cost < best_eval.cost:
            best_w = candidate_w.copy()
            best_eval = candidate_eval

        if candidate_eval.is_feasible and (
            best_feasible_eval is None or candidate_eval.cost < best_feasible_eval.cost
        ):
            best_feasible_w = candidate_w.copy()
            best_feasible_eval = candidate_eval

    return OptimizerResult(
        method="Simulated Annealing",
        best_w=best_w,
        best_eval=best_eval,
        best_feasible_w=best_feasible_w,
        best_feasible_eval=best_feasible_eval,
    )


def _tournament_select(population: np.ndarray, evals: list[EvalResult], rng: np.random.Generator) -> np.ndarray:
    first_idx = int(rng.integers(0, population.shape[0]))
    second_idx = int(rng.integers(0, population.shape[0]))
    return population[first_idx] if evals[first_idx].cost <= evals[second_idx].cost else population[second_idx]


def _uniform_crossover(
    parent_one: np.ndarray,
    parent_two: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    mask = rng.random(parent_one.size) < 0.5
    child_one = np.where(mask, parent_one, parent_two).astype(np.uint8)
    child_two = np.where(mask, parent_two, parent_one).astype(np.uint8)
    return child_one, child_two


def _mutate_bits(individual: np.ndarray, mutpb: float, rng: np.random.Generator) -> np.ndarray:
    flips = rng.random(individual.size) < mutpb
    if np.any(flips):
        individual = individual.copy()
        individual[flips] = 1 - individual[flips]
    return individual


def _optimize_genetic_algorithm(
    evaluate_subset,
    n_pool: int,
    rng: np.random.Generator,
    pop_size: int,
    generations: int,
    cxpb: float,
    mutpb: float | None,
) -> OptimizerResult:
    if mutpb is None:
        mutpb = 1.0 / float(n_pool)

    population = rng.integers(0, 2, size=(pop_size, n_pool), dtype=np.uint8)
    population[0, :] = 1
    evals = [evaluate_subset(individual) for individual in population]

    best_idx = int(np.argmin([item.cost for item in evals]))
    best_w = population[best_idx].copy()
    best_eval = evals[best_idx]
    best_feasible_w = None
    best_feasible_eval = None
    for individual, individual_eval in zip(population, evals):
        if individual_eval.is_feasible and (
            best_feasible_eval is None or individual_eval.cost < best_feasible_eval.cost
        ):
            best_feasible_w = individual.copy()
            best_feasible_eval = individual_eval

    for _ in tqdm(range(generations), desc="Genetic Algorithm", unit="gen"):
        elite_idx = int(np.argmin([item.cost for item in evals]))
        elite = population[elite_idx].copy()
        new_population = [elite]
        while len(new_population) < pop_size:
            parent_one = _tournament_select(population, evals, rng)
            parent_two = _tournament_select(population, evals, rng)
            if rng.random() < cxpb:
                child_one, child_two = _uniform_crossover(parent_one, parent_two, rng)
            else:
                child_one, child_two = parent_one.copy(), parent_two.copy()
            new_population.append(_mutate_bits(child_one, mutpb, rng))
            if len(new_population) < pop_size:
                new_population.append(_mutate_bits(child_two, mutpb, rng))

        population = np.asarray(new_population, dtype=np.uint8)
        evals = [evaluate_subset(individual) for individual in population]
        gen_best_idx = int(np.argmin([item.cost for item in evals]))
        gen_best_w = population[gen_best_idx]
        gen_best_eval = evals[gen_best_idx]

        if gen_best_eval.cost < best_eval.cost:
            best_w = gen_best_w.copy()
            best_eval = gen_best_eval

        for individual, individual_eval in zip(population, evals):
            if individual_eval.is_feasible and (
                best_feasible_eval is None or individual_eval.cost < best_feasible_eval.cost
            ):
                best_feasible_w = individual.copy()
                best_feasible_eval = individual_eval

    return OptimizerResult(
        method="Genetic Algorithm",
        best_w=best_w,
        best_eval=best_eval,
        best_feasible_w=best_feasible_w,
        best_feasible_eval=best_feasible_eval,
    )


def _plot_snr_trends(results_df: pd.DataFrame, output_path: Path, strict_ylim=True) -> None:
    ordered = results_df.sort_values(["snr", "method"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharex=True)
    metric_specs = (
        ("auc_all", "AUC all features"),
        ("auc_fs", "AUC after FS"),
        ("auc_gt", "AUC ground truth"),
    )

    for axis, (metric_column, title) in zip(axes, metric_specs):
        for method_name, part in ordered.groupby("method"):
            style = METHOD_STYLES.get(method_name, {"color": "tab:gray", "marker": "o"})
            part = part.sort_values("snr")
            axis.plot(
                part["snr"],
                part[metric_column],
                marker=style["marker"],
                linewidth=LINE_WIDTH,
                markersize=MARKER_SIZE,
                color=style["color"],
                label=method_name,
            )
        axis.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
        axis.set_xlabel("SNR (linear scale)", fontsize=LABEL_SIZE, fontweight="bold")
        axis.set_ylabel("AUC", fontsize=LABEL_SIZE, fontweight="bold")
        if strict_ylim:
            axis.set_ylim(0.0, 1.05)
        axis.grid(True, alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, fontsize=LEGEND_SIZE, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    set_global_seed(args.seed)

    output_dir = _timestamped_run_dir(Path(args.output_root))
    plot_path = output_dir / "plots" / "snr_impact_trends.png"
    constraints = HardeningConstraints(
        max_auc_all=args.low_auc_threshold,
        min_auc_gt=args.min_gt_auc,
        min_dataset_size=args.min_dataset_size,
        min_minority_ratio=args.min_minority_ratio,
    )

    all_rows: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []
    if args.reference_results:
        reference_path = Path(args.reference_results).expanduser().resolve()
        reference_df = pd.read_csv(reference_path)
        missing_columns = {"method", "snr"} - set(reference_df.columns)
        if missing_columns:
            raise ValueError(
                f"Reference results are missing required columns: {sorted(missing_columns)}"
            )
        requested_snr = {float(snr) for snr in args.snr_values}
        reference_snr = set(pd.to_numeric(reference_df["snr"], errors="raise"))
        overlapping_snr = requested_snr & reference_snr
        if overlapping_snr:
            raise ValueError(
                "Reference results overlap requested SNR values: "
                f"{sorted(overlapping_snr)}. Run only new values when extending a comparison."
            )
        all_rows.extend(reference_df.to_dict(orient="records"))

    for snr in args.snr_values:
        print(f"\n=== Running SNR={snr:g} ===")
        X, y, gt_indices = generate_spiked_covariance_dataset(
            n_samples=args.n_samples,
            p_features=args.p_features,
            n_spikes=args.n_spikes,
            n_active_features=args.n_active_features,
            snr=snr,
            positive_rate=args.positive_rate,
            random_state=args.seed,
        )
        X_pool, X_test, y_pool, y_test = _split_pool_test(X, y, args.seed, args.train_size)

        all_rows.append(
            {
                **(baseline_row := _evaluate_method_row(
                "Baseline",
                X_pool,
                y_pool,
                X_test,
                y_test,
                args.seed,
                args.fs_k,
                gt_indices,
                {"snr": float(snr), "peeling_status": "not_run"},
            )),
                "feasible": _row_is_feasible(baseline_row, constraints),
            }
        )

        peel = peeling_procedure(
            X_train=X_pool,
            y_train=y_pool,
            X_test=X_test,
            y_test=y_test,
            tau=args.tau,
            low_auc_threshold=args.low_auc_threshold,
            random_state=args.seed,
        )
        X_peeled, y_peeled, peeling_status = peel["X_star"], peel["y_star"], peel["final_status"]
        all_rows.append(
            {
                **(peeling_row := _evaluate_method_row(
                "Random Peeling",
                X_peeled,
                y_peeled,
                X_test,
                y_test,
                args.seed,
                args.fs_k,
                gt_indices,
                {"snr": float(snr), "peeling_status": peeling_status},
            )),
                "feasible": _row_is_feasible(peeling_row, constraints),
            }
        )

        evaluator = _build_subset_evaluator(X_pool, y_pool, X_test, y_test, gt_indices, args.seed, constraints)
        sa_result = _optimize_simulated_annealing(
            evaluate_subset=evaluator,
            n_pool=X_pool.shape[0],
            rng=np.random.default_rng(args.seed),
            iters=args.sa_iters,
            temp0=args.sa_temp0,
            temp_min=args.sa_temp_min,
        )
        ga_result = _optimize_genetic_algorithm(
            evaluate_subset=evaluator,
            n_pool=X_pool.shape[0],
            rng=np.random.default_rng(args.seed + 1),
            pop_size=args.ga_pop_size,
            generations=args.ga_generations,
            cxpb=args.ga_cxpb,
            mutpb=args.ga_mutpb,
        )

        for result in (sa_result, ga_result):
            selected = np.flatnonzero(np.asarray(result.best_w, dtype=np.uint8))
            X_sub = X_pool[selected]
            y_sub = y_pool[selected]
            method_row = _evaluate_method_row(
                result.method,
                X_sub,
                y_sub,
                X_test,
                y_test,
                args.seed,
                args.fs_k,
                gt_indices,
                {
                    "snr": float(snr),
                    "peeling_status": "not_applicable",
                    "feasible": bool(result.best_eval.is_feasible),
                    "optimizer_cost": float(result.best_eval.cost),
                    "optimizer_selected_size": int(result.best_eval.selected_size),
                    "optimizer_total_penalty": float(result.best_eval.total_penalty),
                    "optimizer_hardness_penalty": float(result.best_eval.hardness_penalty),
                    "optimizer_size_penalty": float(result.best_eval.size_penalty),
                    "optimizer_balance_penalty": float(result.best_eval.balance_penalty),
                    "optimizer_gt_penalty": float(result.best_eval.gt_penalty),
                },
            )
            all_rows.append(method_row)
            optimizer_rows.append(
                {
                    "snr": float(snr),
                    "method": result.method,
                    "best": asdict(result.best_eval),
                    "best_feasible": asdict(result.best_feasible_eval) if result.best_feasible_eval else None,
                }
            )

    results_df = pd.DataFrame(all_rows)
    optimizer_df = pd.DataFrame(optimizer_rows)
    results_csv = output_dir / "snr_impact_results.csv"
    optimizer_csv = output_dir / "snr_impact_optimizer_diagnostics.csv"
    summary_json = output_dir / "snr_impact_summary.json"

    results_df.to_csv(results_csv, index=False)
    optimizer_df.to_csv(optimizer_csv, index=False)
    _plot_snr_trends(results_df, plot_path, strict_ylim=True)
    plot_path = output_dir / "plots" / "snr_impact_trends_2.png"
    _plot_snr_trends(results_df, plot_path, strict_ylim=False)


    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment": "snr_impact",
                "output_dir": output_dir,
                "plot_path": plot_path,
                "config": vars(args),
                "constraints": asdict(constraints),
                "results": results_df.to_dict(orient="records"),
                "optimizers": optimizer_rows,
            },
            handle,
            indent=2,
            default=_json_default,
        )

    print("Saved SNR impact artifacts:")
    print(f"- output_dir: {output_dir}")
    print(f"- results_csv: {results_csv}")
    print(f"- optimizer_csv: {optimizer_csv}")
    print(f"- summary_json: {summary_json}")
    print(f"- plot: {plot_path}")


if __name__ == "__main__":
    main()
