#!/usr/bin/env python3
"""Run Phase 6.0.0 (Parts A and C): size-neutral costs and Continuous Sample STG.

One process runs one (track, cost variant). Tracks:
  model1   -- spiked covariance (P=5000, |GT|=5, local SNR 3.0), 200 / 200 / 200 pool / test / holdout
  model2   -- Madelon (P=2000, |GT|=10, class_sep=1.3), 250 / 250 / 250
  model3   -- sparse linear, signed beta (P=5000, |GT|=5, local SNR 3.0), 200 / 200 / 200 (Report 5)
  relathe, pcmac, basehock -- real text datasets (scikit-feature .mat files); GT is unknown, so a
              Pseudo-GT (top-k features of the best full-data selector) replaces it.

Cost variants (src.sample_gating.build_cost_evaluator):
  v1 -- Cost_1 = penalties only (size-neutral)
  v2 -- Cost_2 = -lambda_size * selected_N + penalties
  legacy -- Report 4/5 cost = +selected_N + penalties (src.hardening.build_subset_evaluator, unchanged)

Phase 6.0.2 options: --fs-check multi (in-loop AUC_AFTER_FS = max over the three reporting selectors,
also for the legacy cost) and --stg-l1-proxy (STG-DualProxy: soft L1-LinearSVC term in the gate loss);
--stg-name / --stg-short rename the STG method and its controls so variants stay distinguishable.

Methods per seed: Baseline, Random Peeling, SA, GA, Sample STG, and R size-matched random controls
for Peeling, SA, GA and STG (same per-class counts as the method's mask). Every mask is scored with
the full 3-selector evaluation on the test split (search split) and on an independent holdout split.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from generate_linear_snr_dataset import generate_linear_snr_dataset
from generate_madelon_like_dataset import generate_madelon_like_dataset
from generate_spiked_covariance import generate_spiked_covariance_dataset
from run_phase_5_0_0_benchmark import _matched_control_masks, _score_subset
from src.hardening import (
    HardeningConstraints,
    build_subset_evaluator,
    fit_etree_auc,
    json_default,
    optimize_genetic_algorithm,
    optimize_simulated_annealing,
    split_pool_test,
    timestamped_run_dir,
)
from src.peeling import peeling_procedure
from src.sample_gating import build_cost_evaluator, n_true_evals, optimize_sample_stg
from src.utils import set_global_seed

TRACK_LABELS = {
    "model1": "Model 1 (Spiked Covariance)",
    "model2": "Model 2 (Madelon)",
    "model3": "Model 3 (Sparse Linear)",
    "relathe": "RELATHE (text)",
    "pcmac": "PCMAC (text)",
    "basehock": "BASEHOCK (text)",
}
REAL_DIR = Path("data/Standard Difficulty Data Collections/scikit-feature")
REAL_FILES = {"relathe": "RELATHE.mat", "pcmac": "PCMAC.mat", "basehock": "BASEHOCK.mat"}
SYNTH_SIZES = {"model1": (200, 200, 200, 5000, 5), "model2": (250, 250, 250, 2000, 10),
               "model3": (200, 200, 200, 5000, 5)}
# Gate size weight per cost variant; legacy (+N) is -1 (the STG surrogate then also rewards a small N).
SIZE_WEIGHT = {"v1": 0.0, "legacy": -1.0}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6.0.0 hardening benchmark (one track x cost per process).")
    parser.add_argument("--track", required=True, choices=sorted(TRACK_LABELS))
    parser.add_argument("--cost", required=True, choices=["v1", "v2", "legacy"])
    parser.add_argument("--lambda-size", type=float, default=0.25, help="Cost_2 size reward per kept sample.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--snr", type=float, default=3.0)
    parser.add_argument("--madelon-class-sep", type=float, default=1.3)
    parser.add_argument("--pseudo-gt-k", type=int, default=10)
    parser.add_argument("--real-pool", type=int, default=400)
    parser.add_argument("--real-test", type=int, default=400)
    parser.add_argument("--max-auc", type=float, default=0.70)
    parser.add_argument("--min-gt-auc", type=float, default=None, help="Default 0.90 synthetic, 0.85 real.")
    parser.add_argument("--min-dataset-size", type=int, default=50)
    parser.add_argument("--min-minority-ratio", type=float, default=0.40)
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument("--sa-iters", type=int, default=1000)
    parser.add_argument("--ga-pop-size", type=int, default=50)
    parser.add_argument("--ga-generations", type=int, default=40)
    parser.add_argument("--stg-steps", type=int, default=300)
    parser.add_argument("--stg-lr", type=float, default=0.05)
    parser.add_argument("--stg-sigma", type=float, default=0.5)
    parser.add_argument("--stg-l1-proxy", action="store_true", help="Add the soft L1-LinearSVC surrogate (6.0.2).")
    parser.add_argument("--stg-name", type=str, default="Sample STG")
    parser.add_argument("--stg-short", type=str, default="STG", help="Control label prefix for the STG method.")
    parser.add_argument("--fs-check", choices=["anova", "multi"], default="anova",
                        help="In-loop AUC_AFTER_FS: ANOVA only (Reports 4-6.0.1) or max over 3 selectors (6.0.2).")
    parser.add_argument("--n-controls", type=int, default=20)
    parser.add_argument("--methods", nargs="+", default=["peeling", "sa", "ga", "stg"],
                        choices=["peeling", "sa", "ga", "stg"])
    parser.add_argument("--output-root", type=str, default=None)
    return parser.parse_args()


# ----------------------------------------------------------------------------- data


def load_real_dataset(track: str) -> tuple[np.ndarray, np.ndarray]:
    mat = sio.loadmat(REAL_DIR / REAL_FILES[track])
    X = np.asarray(mat["X"], dtype=np.float64)
    y_raw = np.asarray(mat["Y"]).reshape(-1)
    y = (y_raw == np.max(y_raw)).astype(np.int64)
    return X, y


def pseudo_gt(X: np.ndarray, y: np.ndarray, k: int, seed: int = 0) -> dict[str, Any]:
    """Pick the full-data selector (ExtraTrees / L1-LinearSVC / mutual information) whose top-k
    features give the best 5-fold CV AUC; its top-k set is the Pseudo-GT support.

    The selectors see the full dataset (as specified for Part C), so the CV AUC is optimistic; the
    benchmark re-measures AUC_gt on test/holdout with the pool-trained classifier.
    """
    rankings = {
        "ExtraTrees": ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=-1,
                                           class_weight="balanced").fit(X, y).feature_importances_,
        "LinearSVC-L1": np.abs(LinearSVC(penalty="l1", dual=False, C=0.1, max_iter=50000,
                                         random_state=seed).fit(X, y).coef_).ravel(),
        "MutualInfo": mutual_info_classif(X, y, random_state=seed, discrete_features=False),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {}
    for name, imp in rankings.items():
        top = np.argsort(-imp)[:k]
        scores[name] = float(np.mean([fit_etree_auc(X[tr][:, top], y[tr], X[te][:, top], y[te], seed)
                                      for tr, te in cv.split(X, y)]))
    best = max(scores, key=scores.get)
    return {"selector": best, "cv_auc": scores, "indices": np.sort(np.argsort(-rankings[best])[:k])}


def _split(track: str, seed: int, args: argparse.Namespace, real: tuple | None):
    if track in SYNTH_SIZES:
        n_pool, n_test, n_hold, p, n_gt = SYNTH_SIZES[track]
        n_total = n_pool + n_test + n_hold
        if track == "model1":
            X, y, gt = generate_spiked_covariance_dataset(
                n_samples=n_total, p_features=p, n_spikes=5, n_active_features=n_gt, snr=args.snr,
                positive_rate=0.5, random_state=seed)
        elif track == "model3":
            X, y, gt = generate_linear_snr_dataset(
                n_samples=n_total, p_features=p, n_active_features=n_gt, snr=args.snr,
                random_state=seed, signed_beta=True)
        else:
            X, y, _, gt, _, _ = generate_madelon_like_dataset(
                n_samples=n_total, n_features=p, n_informative=n_gt, n_redundant=0, n_repeated=0,
                n_clusters_per_class=2, class_sep=args.madelon_class_sep, flip_y=0.01, random_state=seed)
    else:
        X, y, gt = real
        n_pool, n_test = args.real_pool, args.real_test
        n_total = X.shape[0]
    X_rest, X_hold, y_rest, y_hold = split_pool_test(X, y, seed, (n_pool + n_test) / n_total)
    X_pool, X_test, y_pool, y_test = split_pool_test(X_rest, y_rest, seed, n_pool / X_rest.shape[0])
    return X_pool, y_pool, X_test, y_test, X_hold, y_hold, np.asarray(gt, dtype=np.int64)


# ----------------------------------------------------------------------------- one seed


def _run_seed(track: str, seed: int, args: argparse.Namespace, real: tuple | None):
    X_pool, y_pool, X_test, y_test, X_hold, y_hold, gt = _split(track, seed, args, real)
    k = int(gt.size)
    eval_sets = {"test": (X_test, y_test), "holdout": (X_hold, y_hold)}
    constraints = HardeningConstraints(
        max_auc_all=args.max_auc, min_auc_gt=args.min_gt_auc,
        min_dataset_size=args.min_dataset_size, min_minority_ratio=args.min_minority_ratio)
    size_weight = SIZE_WEIGHT.get(args.cost, args.lambda_size)
    if args.cost == "legacy" and args.fs_check == "anova":
        evaluator = build_subset_evaluator(X_pool, y_pool, X_test, y_test, gt, seed, constraints, fs_k=k)
    else:
        evaluator = build_cost_evaluator(X_pool, y_pool, X_test, y_test, gt, seed, constraints, fs_k=k,
                                         size_weight=size_weight, fs_check=args.fs_check)
    rows: list[dict[str, Any]] = []
    diag: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    control_rng = np.random.default_rng(seed + 1000)

    def add(method: str, X_sub: np.ndarray, y_sub: np.ndarray, extra: dict[str, Any]) -> None:
        for row in _score_subset(X_sub, y_sub, eval_sets, gt, seed, k):
            rows.append({"track": track, "cost": args.cost, "seed": seed, "method": method, **extra, **row})

    def add_mask(method: str, w: np.ndarray, extra: dict[str, Any]) -> None:
        idx = np.flatnonzero(w)
        add(method, X_pool[idx], y_pool[idx], extra)

    def add_controls(short: str, w_ref: np.ndarray) -> None:
        for rep, w in enumerate(_matched_control_masks(w_ref, y_pool, args.n_controls, control_rng)):
            ev = evaluator(w)
            add_mask(f"{short} Control", w, {"control_rep": rep, "optimizer_feasible": ev.is_feasible,
                                             "optimizer_cost": ev.cost})
            diag.append({"track": track, "cost": args.cost, "seed": seed, "method": f"{short} Control",
                         "control_rep": rep, **asdict(ev)})

    t0 = time.time()
    w_full = np.ones(X_pool.shape[0], dtype=np.uint8)
    base_eval = evaluator(w_full)
    add_mask("Baseline", w_full, {"optimizer_feasible": base_eval.is_feasible, "optimizer_cost": base_eval.cost})
    timings = {}

    if "peeling" in args.methods:
        t = time.time()
        peel = peeling_procedure(X_train=X_pool, y_train=y_pool, X_test=X_test, y_test=y_test,
                                 tau=args.tau, low_auc_threshold=args.max_auc, random_state=seed)
        timings["Random Peeling"] = time.time() - t
        add("Random Peeling", peel["X_star"], peel["y_star"], {"peeling_status": peel["final_status"]})
        # Peeling returns arrays, not a mask; a control only needs the per-class counts.
        w_peel = np.zeros_like(w_full)
        for label in np.unique(y_pool):
            count = int(np.sum(peel["y_star"] == label))
            w_peel[np.flatnonzero(y_pool == label)[:count]] = 1
        add_controls("Peeling", w_peel)

    results = []
    if "sa" in args.methods:
        t = time.time()
        sa = optimize_simulated_annealing(evaluator, X_pool.shape[0], np.random.default_rng(seed),
                                          iters=args.sa_iters, temp0=1.0, temp_min=1e-3)
        timings["Simulated Annealing"] = time.time() - t
        results.append((sa, "SA", args.sa_iters))
    if "ga" in args.methods:
        t = time.time()
        ga = optimize_genetic_algorithm(evaluator, X_pool.shape[0], np.random.default_rng(seed + 1),
                                        pop_size=args.ga_pop_size, generations=args.ga_generations,
                                        cxpb=0.8, mutpb=None)
        timings["Genetic Algorithm"] = time.time() - t
        results.append((ga, "GA", args.ga_pop_size * (args.ga_generations + 1)))
    if "stg" in args.methods:
        t = time.time()
        stg, history = optimize_sample_stg(
            X_pool, y_pool, X_test, y_test, gt, evaluator, constraints, seed + 2, fs_k=k,
            size_weight=size_weight, steps=args.stg_steps, lr=args.stg_lr, sigma=args.stg_sigma,
            l1_proxy=args.stg_l1_proxy, method_name=args.stg_name)
        timings[args.stg_name] = time.time() - t
        history_rows.extend({"track": track, "cost": args.cost, "seed": seed, **h} for h in history)
        results.append((stg, args.stg_short, n_true_evals(history) + 1))

    for result, short, budget in results:
        w = np.asarray(result.best_w, dtype=np.uint8)
        ev = result.best_eval
        add_mask(result.method, w, {"optimizer_feasible": ev.is_feasible, "optimizer_cost": ev.cost,
                                    "inloop_auc_all": ev.auc_all, "inloop_auc_after_fs": ev.auc_after_fs,
                                    "inloop_auc_gt": ev.auc_gt, "true_cost_evals": budget,
                                    "runtime_s": timings[result.method]})
        diag.append({"track": track, "cost": args.cost, "seed": seed, "method": result.method,
                     "true_cost_evals": budget, "runtime_s": timings[result.method], **asdict(ev)})
        add_controls(short, w)

    print(f"[{track}/{args.cost}] seed={seed} done in {time.time() - t0:.0f}s "
          + ", ".join(f"{r.method} N={r.best_eval.selected_size} feas={r.best_eval.is_feasible}"
                      for r, _, _ in results), flush=True)
    return rows, diag, history_rows


def main() -> None:
    args = _parse_args()
    real_tracks = set(REAL_FILES)
    if args.min_gt_auc is None:
        args.min_gt_auc = 0.85 if args.track in real_tracks else 0.90
    suffix = f"_k{args.pseudo_gt_k}" if args.track in real_tracks else ""
    output_root = args.output_root or f"output/phase_6_0_0/{args.track}{suffix}_{args.cost}"
    output_dir = timestamped_run_dir(Path(output_root))

    real, pgt_info = None, None
    if args.track in real_tracks:
        X, y = load_real_dataset(args.track)
        pgt_info = pseudo_gt(X, y, args.pseudo_gt_k)
        real = (X, y, pgt_info["indices"])
        print(f"[{args.track}] X={X.shape}, Pseudo-GT selector={pgt_info['selector']} "
              f"cv_auc={pgt_info['cv_auc']}", flush=True)

    all_rows, all_diag, all_hist = [], [], []
    for seed in args.seeds:
        print(f"=== {TRACK_LABELS[args.track]} / cost {args.cost}: seed={seed} ===", flush=True)
        set_global_seed(seed)
        rows, diag, hist = _run_seed(args.track, seed, args, real)
        all_rows += rows
        all_diag += diag
        all_hist += hist
        pd.DataFrame(all_rows).to_csv(output_dir / "phase_6_0_0_results_per_seed.csv", index=False)
        pd.DataFrame(all_diag).to_csv(output_dir / "phase_6_0_0_optimizer_diagnostics.csv", index=False)
        pd.DataFrame(all_hist).to_csv(output_dir / "phase_6_0_0_stg_history.csv", index=False)

    config = dict(vars(args), track_label=TRACK_LABELS[args.track],
                  size_weight=SIZE_WEIGHT.get(args.cost, args.lambda_size))
    if args.track in SYNTH_SIZES:
        config.update(zip(("n_pool", "n_test", "n_holdout", "p_features", "n_gt"), SYNTH_SIZES[args.track]))
    if pgt_info is not None:
        config["pseudo_gt"] = pgt_info
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, default=json_default)
    print(f"Saved Phase 6.0.0 {args.track}/{args.cost} artifacts to {output_dir}")


if __name__ == "__main__":
    main()
