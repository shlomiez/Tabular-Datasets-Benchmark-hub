#!/usr/bin/env python3
"""Phase 6.0.0 Part B: Madelon (make_classification) parameter grid and hardening phase diagram.

For every grid cell and seed: generate a fresh Madelon dataset, split 250 / 250 / 250
(pool / test / holdout; the pool size changes only in the n_pool sweep), score the Baseline with
the full 3-selector evaluation, then try to harden the pool with Cost_1 (size-neutral) using
Sample STG and a short GA (both scored with the full evaluation on test and holdout).

Grids:
  core       class_sep {0.8, ..., 2.2} x n_informative {5, 10, 15, 20}       (other params = Model 2)
  secondary  one factor at a time at n_informative = 10, class_sep {1.0, 1.4, 1.8}:
             n_redundant {0, 5, 10, 20}, n_clusters_per_class {1, 2, 4, 8},
             flip_y {0, 0.01, 0.05, 0.10}, n_features {500, 1000, 2000, 5000}, n_pool {100, 250, 500}

GT = informative features (redundant features are linear mixtures of them and count as FS misses);
FS budget k = n_informative.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL2 = dict(n_informative=10, n_redundant=0, n_clusters_per_class=2, flip_y=0.01, n_features=2000,
              n_pool=250, class_sep=1.3)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6.0.0 Madelon phase-transition grid.")
    parser.add_argument("--grid", required=True, choices=["core", "secondary"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cpus-per-worker", type=int, default=3)
    parser.add_argument("--ga-pop-size", type=int, default=20)
    parser.add_argument("--ga-generations", type=int, default=10)
    parser.add_argument("--stg-steps", type=int, default=200)
    parser.add_argument("--output-root", default="output/phase_6_0_0/madelon_grid")
    return parser.parse_args()


def _cells(grid: str) -> list[dict[str, Any]]:
    cells = []
    if grid == "core":
        for sep, n_inf in itertools.product(np.round(np.arange(0.8, 2.21, 0.2), 1), (5, 10, 15, 20)):
            cells.append(dict(MODEL2, class_sep=float(sep), n_informative=n_inf, factor="core"))
        return cells
    sweeps = {
        "n_redundant": (0, 5, 10, 20),
        "n_clusters_per_class": (1, 2, 4, 8),
        "flip_y": (0.0, 0.01, 0.05, 0.10),
        "n_features": (500, 1000, 2000, 5000),
        "n_pool": (100, 250, 500),
    }
    for factor, levels in sweeps.items():
        for level, sep in itertools.product(levels, (1.0, 1.4, 1.8)):
            cells.append(dict(MODEL2, class_sep=sep, **{factor: level}, factor=factor))
    return cells


def _run_cell(task: tuple[dict[str, Any], int, dict[str, Any]]) -> list[dict[str, Any]]:
    cell, seed, budget = task
    from generate_madelon_like_dataset import generate_madelon_like_dataset
    from run_phase_5_0_0_benchmark import _score_subset
    from src.hardening import HardeningConstraints, optimize_genetic_algorithm, split_pool_test
    from src.sample_gating import build_cost_evaluator, n_true_evals, optimize_sample_stg

    n_pool, n_inf = cell["n_pool"], cell["n_informative"]
    n_total = n_pool + 500
    X, y, _, gt, _, _ = generate_madelon_like_dataset(
        n_samples=n_total, n_features=cell["n_features"], n_informative=n_inf,
        n_redundant=cell["n_redundant"], n_repeated=0, n_clusters_per_class=cell["n_clusters_per_class"],
        class_sep=cell["class_sep"], flip_y=cell["flip_y"], random_state=seed)
    X_rest, X_hold, y_rest, y_hold = split_pool_test(X, y, seed, (n_pool + 250) / n_total)
    X_pool, X_test, y_pool, y_test = split_pool_test(X_rest, y_rest, seed, n_pool / X_rest.shape[0])
    eval_sets = {"test": (X_test, y_test), "holdout": (X_hold, y_hold)}
    constraints = HardeningConstraints(0.70, 0.90, 50, 0.40)
    evaluator = build_cost_evaluator(X_pool, y_pool, X_test, y_test, gt, seed, constraints, fs_k=n_inf)

    t0 = time.time()
    out = []

    def score(method: str, w: np.ndarray, extra: dict[str, Any]) -> None:
        idx = np.flatnonzero(w)
        for row in _score_subset(X_pool[idx], y_pool[idx], eval_sets, gt, seed, n_inf):
            out.append({**cell, "seed": seed, "method": method, **extra, **row})

    w_full = np.ones(n_pool, dtype=np.uint8)
    score("Baseline", w_full, {"optimizer_feasible": evaluator(w_full).is_feasible})
    stg, hist = optimize_sample_stg(X_pool, y_pool, X_test, y_test, gt, evaluator, constraints, seed + 2,
                                    fs_k=n_inf, steps=budget["stg_steps"], eval_every=20, n_rank_masks=8)
    score("Sample STG", stg.best_w, {"optimizer_feasible": stg.best_eval.is_feasible,
                                     "true_cost_evals": n_true_evals(hist) + 1})
    ga = optimize_genetic_algorithm(evaluator, n_pool, np.random.default_rng(seed + 1),
                                    pop_size=budget["ga_pop_size"], generations=budget["ga_generations"],
                                    cxpb=0.8, mutpb=None)
    score("Genetic Algorithm", ga.best_w, {"optimizer_feasible": ga.best_eval.is_feasible,
                                           "true_cost_evals": budget["ga_pop_size"] * (budget["ga_generations"] + 1)})
    for row in out:
        row["cell_runtime_s"] = time.time() - t0
    return out


def main() -> None:
    args = _parse_args()
    # Must be set before workers import sklearn/joblib so each worker's ExtraTrees uses few cores.
    os.environ["LOKY_MAX_CPU_COUNT"] = str(args.cpus_per_worker)
    os.environ["TQDM_DISABLE"] = "1"
    out_dir = Path(args.output_root) / args.grid
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"madelon_grid_{args.grid}.csv"
    done: set[tuple] = set()
    rows: list[dict[str, Any]] = []
    if out_csv.exists():  # resume
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {tuple(r) for r in prev[["factor", "class_sep", "n_informative", "n_redundant",
                                        "n_clusters_per_class", "flip_y", "n_features", "n_pool",
                                        "seed"]].drop_duplicates().itertuples(index=False)}
    budget = dict(ga_pop_size=args.ga_pop_size, ga_generations=args.ga_generations, stg_steps=args.stg_steps)
    tasks = [(c, s, budget) for c in _cells(args.grid) for s in args.seeds
             if (c["factor"], c["class_sep"], c["n_informative"], c["n_redundant"], c["n_clusters_per_class"],
                 c["flip_y"], c["n_features"], c["n_pool"], s) not in done]
    print(f"{args.grid}: {len(tasks)} cell-seed tasks to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_run_cell, tasks), 1):
            rows.extend(res)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            c = res[0]
            print(f"[{i}/{len(tasks)}] {c['factor']} sep={c['class_sep']} inf={c['n_informative']} "
                  f"red={c['n_redundant']} clu={c['n_clusters_per_class']} flip={c['flip_y']} "
                  f"P={c['n_features']} pool={c['n_pool']} seed={c['seed']} "
                  f"({c['cell_runtime_s']:.0f}s, elapsed {time.time() - t0:.0f}s)", flush=True)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
