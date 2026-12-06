"""Shared hardening pipeline core: constraints, FS scoring, and SA/GA subset optimizers.

Generalized from run_snr_impact_experiment.py so that multiple synthetic tracks
(spiked covariance, XOR parity, redundancy-free Madelon) can reuse the same
sample-selection hardening protocol instead of re-implementing it per track.
run_snr_impact_experiment.py keeps its own private copy of this logic and is
intentionally left untouched; run_hardening_benchmark.py's madelon track (and every
other track) uses this shared module's evaluate_method_rows_per_selector +
seed-averaged-winner selection, matching run_report_3_2_3_snr_local_fix.py's protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from tqdm import tqdm

from src.model_training import compute_auc
from src.utils import ensure_dir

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


def adaptive_max_auc_all(baseline_auc_all: float, baseline_auc_after_fs: float, cap: float = 0.70) -> float:
    """Baseline-scaled hardness threshold for HardeningConstraints.max_auc_all.

    Mirrors src.peeling.peeling_procedure's LowT formula: min(cap, round(max(baseline_auc_all,
    baseline_auc_after_fs) * 0.9, 2)). Ties the SA/GA cost function's hardness gate to how easy
    the dataset actually is at D=0 (full pool, no hardening) instead of a fixed 0.70 that may sit
    above or below what a given dataset's baseline AUC would ever allow.
    """
    return min(cap, round(max(baseline_auc_all, baseline_auc_after_fs) * 0.9, 2))


@dataclass
class EvalResult:
    cost: float
    auc_all: float
    auc_gt: float
    auc_after_fs: float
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


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def timestamped_run_dir(output_root: Path, run_name: str | None = None) -> Path:
    from datetime import datetime

    output_root = ensure_dir(output_root.expanduser().resolve())
    name = run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = ensure_dir(output_root / name)
    ensure_dir(run_dir / "plots")
    return run_dir


def split_pool_test(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    train_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        return train_test_split(X, y, train_size=train_size, random_state=seed, stratify=y)
    except ValueError:
        return train_test_split(X, y, train_size=train_size, random_state=seed, stratify=None)


def fit_etree_auc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int,
    max_depth: int | None = None,
) -> float:
    if X_train.shape[0] < 2 or X_train.shape[1] == 0:
        return 0.5
    if np.unique(y_train).size < 2 or np.unique(y_eval).size < 2:
        return 0.5

    if max_depth is None:
        # Depth=3 on the full (often p=5000) feature matrix deliberately underpowers the
        # classifier so it can't memorize spurious noise correlations -- that's what makes
        # auc_all a meaningful hardness signal. But a depth-3 tree structurally cannot
        # represent a k-way parity/XOR relationship for k>3 (it needs >=k sequential splits
        # on any root-to-leaf path), so narrow, explicitly-chosen feature subsets (GT columns,
        # FS-selected columns) get enough depth to represent that interaction instead of being
        # capped below what a 5-way XOR ground truth requires.
        max_depth = 3 if X_train.shape[1] > 20 else min(12, X_train.shape[1] + 2)

    model = ExtraTreesClassifier(
        n_estimators=100,
        max_depth=max_depth,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return float(compute_auc(y_eval, model.predict_proba(X_eval)))


def fit_fs_metrics(
    fs_indices: np.ndarray,
    gt_indices: np.ndarray,
) -> tuple[float, float, float]:
    """Compute precision/recall/F1 of selected features against the ground-truth support.

    precision = TP / (TP + FP)  [== TP / k, since FS always returns exactly k features]
    recall    = TP / (TP + FN)
    F1        = TP / (TP + 0.5(FP + FN))

    where TP/FP/FN are counted over set membership of selected vs. ground-truth indices.
    """
    fs_set = set(fs_indices)
    gt_set = set(gt_indices)

    tp = len(fs_set & gt_set)
    fp = len(fs_set - gt_set)
    fn = len(gt_set - fs_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = tp / (tp + 0.5 * (fp + fn)) if (tp + 0.5 * (fp + fn)) > 0 else 0.0

    return float(precision), float(recall), float(f1)


def build_fs_candidates(X_train: np.ndarray, y_train: np.ndarray, seed: int, k: int) -> list[tuple[str, np.ndarray]]:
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


def select_best_fs_subset(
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
    for selector_name, indices in build_fs_candidates(X_train, y_train, seed, k):
        auc_value = fit_etree_auc(X_train[:, indices], y_train, X_test[:, indices], y_test, seed)
        if auc_value > best_auc:
            best_auc = auc_value
            best_indices = indices
            best_name = selector_name
    return float(best_auc), best_indices, best_name


def evaluate_all_fs_candidates(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    k: int,
    gt_indices: np.ndarray,
) -> list[dict[str, Any]]:
    """Score every FS candidate from build_fs_candidates (not just the best one).

    Unlike select_best_fs_subset (which picks a single winner for method-vs-method
    hardening comparisons), this returns one row per selector (ANOVA/ExtraTrees/LinearSVC)
    so per-algorithm FS-recovery comparisons can be reported directly.
    """
    if X_train.shape[1] == 0:
        raise ValueError("Cannot evaluate feature selection on an empty feature matrix.")

    k = max(1, min(k, X_train.shape[1]))
    rows: list[dict[str, Any]] = []
    for selector_name, indices in build_fs_candidates(X_train, y_train, seed, k):
        auc_after_fs = fit_etree_auc(X_train[:, indices], y_train, X_test[:, indices], y_test, seed)
        precision_fs, recall_fs, f1_fs = fit_fs_metrics(indices, gt_indices)
        rows.append(
            {
                "fs_selector": selector_name,
                "fs_k": int(k),
                "auc_after_fs": float(auc_after_fs),
                "precision_fs": float(precision_fs),
                "recall_fs": float(recall_fs),
                "f1_fs": float(f1_fs),
                "fs_feature_count": int(indices.size),
            }
        )
    return rows


def _shared_method_metrics(
    method_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    informative_indices: np.ndarray,
    active_indices: np.ndarray,
    extra: dict[str, Any] | None,
) -> dict[str, Any]:
    auc_all = fit_etree_auc(X_train, y_train, X_test, y_test, seed)
    auc_gt_info = fit_etree_auc(
        X_train[:, informative_indices], y_train, X_test[:, informative_indices], y_test, seed
    )
    auc_gt_all = fit_etree_auc(X_train[:, active_indices], y_train, X_test[:, active_indices], y_test, seed)
    positive_ratio = float(np.mean(y_train == 1)) if y_train.size else 0.0

    shared: dict[str, Any] = {
        "method": method_name,
        "dataset_size_n": int(X_train.shape[0]),
        "auc_all": float(auc_all),
        "auc_gt_info": float(auc_gt_info),
        "auc_gt_all": float(auc_gt_all),
        "positive_ratio": positive_ratio,
        "minority_ratio": float(min(positive_ratio, 1.0 - positive_ratio)),
    }
    if extra:
        shared.update(extra)
    return shared


def evaluate_method_rows(
    method_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    fs_k_scenarios: Sequence[tuple[str, int]],
    informative_indices: np.ndarray,
    active_indices: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Score one method's chosen sample subset under one or more FS-budget scenarios.

    fs_k_scenarios: e.g. [("k50", 50), ("k_gt", 5)] -- one output row per scenario, each
    carrying its own auc_after_fs/precision_fs/recall_fs/f1_fs computed against
    informative_indices (the GT set FS recovery is scored against; equals active_indices
    when there is no redundant/repeated block).
    """
    shared = _shared_method_metrics(
        method_name, X_train, y_train, X_test, y_test, seed, informative_indices, active_indices, extra
    )

    rows: list[dict[str, Any]] = []
    for scenario_label, k in fs_k_scenarios:
        auc_after_fs, fs_indices, fs_selector = select_best_fs_subset(X_train, y_train, X_test, y_test, seed, k)
        precision_fs, recall_fs, f1_fs = fit_fs_metrics(fs_indices, informative_indices)
        row = dict(shared)
        row.update(
            {
                "fs_scenario": scenario_label,
                "fs_k": int(k),
                "auc_after_fs": float(auc_after_fs),
                "precision_fs": float(precision_fs),
                "recall_fs": float(recall_fs),
                "f1_fs": float(f1_fs),
                "fs_selector": fs_selector,
                "fs_feature_count": int(fs_indices.size),
            }
        )
        rows.append(row)
    return rows


def evaluate_method_rows_per_selector(
    method_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    fs_k_scenarios: Sequence[tuple[str, int]],
    informative_indices: np.ndarray,
    active_indices: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Like evaluate_method_rows, but logs every FS candidate (ANOVA/ExtraTrees/LinearSVC)
    as its own row instead of collapsing to a single per-seed best-of-three winner.

    This lets the caller pick the "winning" selector by its AUC averaged over seeds
    (the scientifically meaningful choice) rather than by which selector happens to win
    on each individual seed, which can flip noisily and inflate the reported auc_after_fs.
    """
    shared = _shared_method_metrics(
        method_name, X_train, y_train, X_test, y_test, seed, informative_indices, active_indices, extra
    )

    rows: list[dict[str, Any]] = []
    for scenario_label, k in fs_k_scenarios:
        for fs_row in evaluate_all_fs_candidates(X_train, y_train, X_test, y_test, seed, k, informative_indices):
            row = dict(shared)
            row["fs_scenario"] = scenario_label
            row.update(fs_row)
            rows.append(row)
    return rows


def row_is_feasible(row: dict[str, Any], constraints: HardeningConstraints) -> bool:
    fs_ok = row["auc_after_fs"] <= constraints.max_auc_all if "auc_after_fs" in row else True
    return bool(
        row["auc_all"] <= constraints.max_auc_all
        and fs_ok
        and row["auc_gt_all"] >= constraints.min_auc_gt
        and row["dataset_size_n"] >= constraints.min_dataset_size
        and row["minority_ratio"] >= constraints.min_minority_ratio
    )


def fit_fast_fs_auc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    k: int,
) -> float:
    """Cheap, single-selector AUC_AFTER_FS estimate for use inside the SA/GA search loop.

    Uses ANOVA (SelectKBest/f_classif) -- an O(single F-test pass) selector, unlike the
    ExtraTrees (200-tree fit) or LinearSVC (L1, iterative) candidates in build_fs_candidates
    -- so it stays cheap enough to call on every candidate subset across thousands of SA/GA
    iterations. Final reporting still uses the full ANOVA/ExtraTrees/LinearSVC seed-averaged
    winner via evaluate_method_rows_per_selector; this is only the in-loop hardening signal.
    """
    if X_train.shape[1] == 0 or np.unique(y_train).size < 2 or np.unique(y_test).size < 2:
        return 0.5
    k = max(1, min(k, X_train.shape[1]))
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_train, y_train)
    indices = selector.get_support(indices=True)
    if indices.size == 0:
        return 0.5
    return fit_etree_auc(X_train[:, indices], y_train, X_test[:, indices], y_test, seed)


def build_subset_evaluator(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    gt_indices: np.ndarray,
    seed: int,
    constraints: HardeningConstraints,
    fs_k: int | None = None,
):
    """Build the SA/GA candidate-subset cost function.

    hardness_penalty now fires on max(auc_all, auc_after_fs) exceeding constraints.max_auc_all
    -- not auc_all alone -- so the optimizer can no longer leave a small FS-recoverable subset
    fully intact while only defeating the full-feature classifier (see Report 4.0 Section 4 /
    Report 4.1 for why that gap mattered). auc_after_fs is estimated in-loop by the fast
    ANOVA selector (fit_fast_fs_auc) at k=fs_k (default: |gt_indices|) for speed; gt_penalty
    (on the oracle auc_gt) and the size/balance penalties are unchanged.
    """
    cache: dict[bytes, EvalResult] = {}
    penalty_multiplier = 1000.0
    fs_k = int(gt_indices.size) if fs_k is None else int(fs_k)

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
                auc_after_fs=0.5,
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
        auc_all = fit_etree_auc(X_sub, y_sub, X_test, y_test, seed)
        auc_gt = fit_etree_auc(X_sub[:, gt_indices], y_sub, X_test[:, gt_indices], y_test, seed)
        auc_after_fs = fit_fast_fs_auc(X_sub, y_sub, X_test, y_test, seed, fs_k)

        hardness_penalty = penalty_multiplier * max(0.0, max(auc_all, auc_after_fs) - constraints.max_auc_all)
        gt_penalty = penalty_multiplier * max(0.0, constraints.min_auc_gt - auc_gt)
        size_penalty = penalty_multiplier * max(0.0, float(constraints.min_dataset_size - selected_size))
        balance_penalty = penalty_multiplier * max(0.0, constraints.min_minority_ratio - minority_ratio)
        cost = float(selected_size) + hardness_penalty + gt_penalty + size_penalty + balance_penalty

        result = EvalResult(
            cost=float(cost),
            auc_all=float(auc_all),
            auc_gt=float(auc_gt),
            auc_after_fs=float(auc_after_fs),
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


def optimize_simulated_annealing(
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


def optimize_genetic_algorithm(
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
