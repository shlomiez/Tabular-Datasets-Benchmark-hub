#!/usr/bin/env python3
"""Run Phase 5.0.0: next-generation hardening benchmark with size-matched random controls.

One process runs one model track (so the three tracks can run in parallel):
  model1 -- spiked covariance   (generate_spiked_covariance_dataset, local SNR)
  model2 -- Madelon             (generate_madelon_like_dataset, P=2000, |GT|=10, class_sep=1.3)
  model3 -- sparse linear       (generate_linear_snr_dataset, STG-style signed beta in {-1, +1})

Changes vs. Reports 4.x:
  * Every seed s regenerates a brand-new dataset with random_state=s (all three tracks).
  * SA/GA use the unchanged Report 4.x dual-constraint cost (build_subset_evaluator):
    selected_size + hardness/gt/size/balance penalties.
  * Size-matched random control: for each SA/GA mask w_opt with N_opt samples, draw
    --n-controls random masks with exactly the same per-class counts as w_opt and score them
    with the same full evaluation. The control isolates "adversarial selection" from
    "small-sample degradation".
  * Independent holdout: the optimizer scores candidates on the test split, so a low test AUC
    can also come from fitting the selection to that test split. A third split (holdout, never
    seen by the search) is scored for every method to check that the collapse transfers.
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

from generate_linear_snr_dataset import generate_linear_snr_dataset
from generate_madelon_like_dataset import generate_madelon_like_dataset
from generate_spiked_covariance import generate_spiked_covariance_dataset
from src.hardening import (
    HardeningConstraints,
    build_fs_candidates,
    build_subset_evaluator,
    fit_etree_auc,
    fit_fs_metrics,
    json_default,
    optimize_genetic_algorithm,
    optimize_simulated_annealing,
    split_pool_test,
    timestamped_run_dir,
)
from src.peeling import peeling_procedure
from src.utils import set_global_seed

MODEL_LABELS = {
    "model1": "Model 1 (Spiked Covariance)",
    "model2": "Model 2 (Madelon)",
    "model3": "Model 3 (Sparse Linear, signed beta)",
}
# (n_pool, n_test, n_holdout, P, |GT|) per track. Model 2 keeps the Report 4.1 N=500 dataset
# (250 pool / 250 test) and draws an extra 250-sample holdout from the same generator call.
MODEL_SIZES = {
    "model1": (200, 200, 200, 5000, 5),
    "model2": (250, 250, 250, 2000, 10),
    "model3": (200, 200, 200, 5000, 5),
}
SELECTORS = ("ANOVA", "ExtraTrees", "LinearSVC")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5.0.0 hardening benchmark (one model per process).")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_LABELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--snr", type=float, default=3.0, help="Local SNR for Models 1 and 3.")
    parser.add_argument("--n-spikes", type=int, default=5)
    parser.add_argument("--madelon-class-sep", type=float, default=1.3)
    parser.add_argument("--unsigned-beta", action="store_true", help="Model 3 ablation: all beta*_j = +1.")
    parser.add_argument("--baseline-only", action="store_true", help="Skip peeling/SA/GA/controls.")
    parser.add_argument("--max-auc", type=float, default=0.70)
    parser.add_argument("--min-gt-auc", type=float, default=0.90)
    parser.add_argument("--min-dataset-size", type=int, default=50)
    parser.add_argument("--min-minority-ratio", type=float, default=0.40)
    parser.add_argument("--tau", type=int, default=50)
    parser.add_argument("--sa-iters", type=int, default=1000)
    parser.add_argument("--sa-temp0", type=float, default=1.0)
    parser.add_argument("--sa-temp-min", type=float, default=1e-3)
    parser.add_argument("--ga-pop-size", type=int, default=50)
    parser.add_argument("--ga-generations", type=int, default=40)
    parser.add_argument("--ga-cxpb", type=float, default=0.8)
    parser.add_argument("--ga-mutpb", type=float, default=None)
    parser.add_argument("--n-controls", type=int, default=20, help="Random size-matched masks per optimizer per seed.")
    parser.add_argument("--output-root", type=str, default=None)
    return parser.parse_args()


def _generate(model: str, seed: int, n_total: int, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, _, _, p, n_gt = MODEL_SIZES[model]
    if model == "model1":
        return generate_spiked_covariance_dataset(
            n_samples=n_total, p_features=p, n_spikes=args.n_spikes, n_active_features=n_gt,
            snr=args.snr, positive_rate=0.5, random_state=seed,
        )
    if model == "model3":
        return generate_linear_snr_dataset(
            n_samples=n_total, p_features=p, n_active_features=n_gt, snr=args.snr,
            random_state=seed, signed_beta=not args.unsigned_beta,
        )
    X, y, gt, informative, redundant, repeated = generate_madelon_like_dataset(
        n_samples=n_total, n_features=p, n_informative=n_gt, n_redundant=0, n_repeated=0,
        n_classes=2, n_clusters_per_class=2, class_sep=args.madelon_class_sep, flip_y=0.01,
        random_state=seed,
    )
    assert redundant.size == 0 and repeated.size == 0
    return X, y, informative


def _split(model: str, seed: int, args: argparse.Namespace):
    n_pool, n_test, n_holdout, _, _ = MODEL_SIZES[model]
    X, y, gt = _generate(model, seed, n_pool + n_test + n_holdout, args)
    X_rest, X_hold, y_rest, y_hold = split_pool_test(X, y, seed, (n_pool + n_test) / X.shape[0])
    X_pool, X_test, y_pool, y_test = split_pool_test(X_rest, y_rest, seed, n_pool / X_rest.shape[0])
    return X_pool, y_pool, X_test, y_test, X_hold, y_hold, np.asarray(gt, dtype=np.int64)


def _score_subset(
    X_sub: np.ndarray, y_sub: np.ndarray, eval_sets: dict[str, tuple[np.ndarray, np.ndarray]],
    gt: np.ndarray, seed: int, k: int,
) -> list[dict[str, Any]]:
    """Full (3-selector) evaluation of one sample subset on every eval split.

    One row per FS selector; split-specific AUCs carry a suffix ("" for test, "_holdout").
    Selectors are fit once on the subset and re-used for every split.
    """
    shared: dict[str, Any] = {
        "dataset_size_n": int(X_sub.shape[0]),
        "positive_ratio": float(np.mean(y_sub == 1)),
    }
    shared["minority_ratio"] = float(min(shared["positive_ratio"], 1.0 - shared["positive_ratio"]))
    for split, (X_eval, y_eval) in eval_sets.items():
        suffix = "" if split == "test" else f"_{split}"
        shared[f"auc_all{suffix}"] = fit_etree_auc(X_sub, y_sub, X_eval, y_eval, seed)
        shared[f"auc_gt_all{suffix}"] = fit_etree_auc(X_sub[:, gt], y_sub, X_eval[:, gt], y_eval, seed)

    rows = []
    for selector, indices in build_fs_candidates(X_sub, y_sub, seed, k):
        precision, recall, f1 = fit_fs_metrics(indices, gt)
        row = dict(shared, fs_selector=selector, fs_k=int(k), precision_fs=precision, recall_fs=recall, f1_fs=f1)
        for split, (X_eval, y_eval) in eval_sets.items():
            suffix = "" if split == "test" else f"_{split}"
            row[f"auc_after_fs{suffix}"] = fit_etree_auc(
                X_sub[:, indices], y_sub, X_eval[:, indices], y_eval, seed
            )
        rows.append(row)
    return rows


def _matched_control_masks(
    w_opt: np.ndarray, y_pool: np.ndarray, n_controls: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Random masks with exactly the same per-class sample counts as w_opt (so N and balance match)."""
    masks = []
    counts = {label: int(np.sum(y_pool[w_opt.astype(bool)] == label)) for label in np.unique(y_pool)}
    for _ in range(n_controls):
        w = np.zeros_like(w_opt, dtype=np.uint8)
        for label, count in counts.items():
            w[rng.choice(np.flatnonzero(y_pool == label), size=count, replace=False)] = 1
        masks.append(w)
    return masks


def _run_seed(model: str, seed: int, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    X_pool, y_pool, X_test, y_test, X_hold, y_hold, gt = _split(model, seed, args)
    k = int(gt.size)
    eval_sets = {"test": (X_test, y_test), "holdout": (X_hold, y_hold)}
    constraints = HardeningConstraints(
        max_auc_all=args.max_auc,
        min_auc_gt=args.min_gt_auc,
        min_dataset_size=args.min_dataset_size,
        min_minority_ratio=args.min_minority_ratio,
    )
    rows: list[dict[str, Any]] = []
    optimizer_rows: list[dict[str, Any]] = []

    def add(method: str, mask_or_xy, extra: dict[str, Any]) -> None:
        if isinstance(mask_or_xy, np.ndarray):
            idx = np.flatnonzero(mask_or_xy)
            X_sub, y_sub = X_pool[idx], y_pool[idx]
        else:
            X_sub, y_sub = mask_or_xy
        for row in _score_subset(X_sub, y_sub, eval_sets, gt, seed, k):
            rows.append({"model": model, "seed": seed, "method": method, **extra, **row})

    t0 = time.time()
    add("Baseline", np.ones(X_pool.shape[0], dtype=np.uint8), {})
    if args.baseline_only:
        return rows, optimizer_rows

    peel = peeling_procedure(
        X_train=X_pool, y_train=y_pool, X_test=X_test, y_test=y_test,
        tau=args.tau, low_auc_threshold=args.max_auc, random_state=seed,
    )
    add("Random Peeling", (peel["X_star"], peel["y_star"]), {"peeling_status": peel["final_status"]})

    evaluator = build_subset_evaluator(
        X_pool, y_pool, X_test, y_test, gt, seed, constraints, fs_k=k
    )
    sa = optimize_simulated_annealing(
        evaluate_subset=evaluator, n_pool=X_pool.shape[0], rng=np.random.default_rng(seed),
        iters=args.sa_iters, temp0=args.sa_temp0, temp_min=args.sa_temp_min,
    )
    ga = optimize_genetic_algorithm(
        evaluate_subset=evaluator, n_pool=X_pool.shape[0], rng=np.random.default_rng(seed + 1),
        pop_size=args.ga_pop_size, generations=args.ga_generations, cxpb=args.ga_cxpb, mutpb=args.ga_mutpb,
    )

    control_rng = np.random.default_rng(seed + 1000)
    for result, short in ((sa, "SA"), (ga, "GA")):
        w_opt = np.asarray(result.best_w, dtype=np.uint8)
        add(
            result.method,
            w_opt,
            {
                "optimizer_feasible": bool(result.best_eval.is_feasible),
                "optimizer_cost": float(result.best_eval.cost),
                "inloop_auc_all": result.best_eval.auc_all,
                "inloop_auc_after_fs": result.best_eval.auc_after_fs,
                "inloop_auc_gt": result.best_eval.auc_gt,
            },
        )
        optimizer_rows.append(
            {"model": model, "seed": seed, "method": result.method, "role": "optimizer", **asdict(result.best_eval)}
        )
        for rep, w_ctrl in enumerate(_matched_control_masks(w_opt, y_pool, args.n_controls, control_rng)):
            ctrl_eval = evaluator(w_ctrl)
            add(
                f"{short} Control",
                w_ctrl,
                {
                    "control_rep": rep,
                    "optimizer_feasible": bool(ctrl_eval.is_feasible),
                    "optimizer_cost": float(ctrl_eval.cost),
                    "inloop_auc_all": ctrl_eval.auc_all,
                    "inloop_auc_after_fs": ctrl_eval.auc_after_fs,
                    "inloop_auc_gt": ctrl_eval.auc_gt,
                },
            )
            optimizer_rows.append(
                {"model": model, "seed": seed, "method": f"{short} Control", "role": "control",
                 "control_rep": rep, **asdict(ctrl_eval)}
            )
    print(f"[{model}] seed={seed} done in {time.time() - t0:.0f}s "
          f"(SA N={sa.best_eval.selected_size}, GA N={ga.best_eval.selected_size})", flush=True)
    return rows, optimizer_rows


def main() -> None:
    args = _parse_args()
    if args.unsigned_beta and args.model != "model3":
        raise ValueError("--unsigned-beta only applies to model3.")
    if args.unsigned_beta:
        MODEL_LABELS["model3"] = "Model 3 (Sparse Linear, unsigned beta ablation)"
    output_root = args.output_root or f"output/phase_5_0_0/{args.model}"
    output_dir = timestamped_run_dir(Path(output_root))

    all_rows: list[dict[str, Any]] = []
    all_opt: list[dict[str, Any]] = []
    for seed in args.seeds:
        print(f"=== {MODEL_LABELS[args.model]}: seed={seed} (regenerating dataset with random_state={seed}) ===",
              flush=True)
        set_global_seed(seed)
        rows, opt_rows = _run_seed(args.model, seed, args)
        all_rows.extend(rows)
        all_opt.extend(opt_rows)
        # Write after every seed so a crash keeps finished seeds.
        pd.DataFrame(all_rows).to_csv(output_dir / "phase_5_0_0_results_per_seed.csv", index=False)
        pd.DataFrame(all_opt).to_csv(output_dir / "phase_5_0_0_optimizer_diagnostics.csv", index=False)

    n_pool, n_test, n_holdout, p, n_gt = MODEL_SIZES[args.model]
    config = dict(vars(args), n_pool=n_pool, n_test=n_test, n_holdout=n_holdout, p_features=p, n_gt=n_gt,
                  per_seed_regeneration=True, model_label=MODEL_LABELS[args.model])
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, default=json_default)
    print(f"Saved Phase 5.0.0 {args.model} artifacts to {output_dir}")


if __name__ == "__main__":
    main()
