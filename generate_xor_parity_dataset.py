#!/usr/bin/env python3
"""Generate a 5-way parity XOR synthetic dataset (STG-style nonlinear baseline).

This script exposes a reusable function:
    generate_xor_parity_dataset(n_samples, p_features, n_active_features, random_state)

and a CLI for writing an .npz artifact that is immediately usable with scikit-learn.

Unlike the spiked-covariance and Madelon-like generators, the active features are
NOT shuffled into random column positions: the ground-truth support is fixed at
indices 0..n_active_features-1, matching the track specification. The label is the
parity (XOR) of the active Bernoulli(0.5) features, so any strict subset of the
active features carries zero marginal predictive value -- recovering the full
active set is all-or-nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def _validate_inputs(n_samples: int, p_features: int, n_active_features: int) -> None:
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")
    if p_features <= 0:
        raise ValueError("p_features must be > 0")
    if n_active_features <= 0:
        raise ValueError("n_active_features must be > 0")
    if n_active_features > p_features:
        raise ValueError("n_active_features must be <= p_features")


def generate_xor_parity_dataset(
    n_samples: int,
    p_features: int,
    n_active_features: int = 5,
    *,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an n-way parity (XOR) dataset for feature selection.

    Args:
        n_samples: Number of observations.
        p_features: Total number of observed features.
        n_active_features: Number of active Bernoulli(0.5) features whose XOR
            defines the label. Fixed at column indices 0..n_active_features-1.
        random_state: Seed for reproducibility.

    Returns:
        X: Feature matrix of shape (n_samples, p_features), dtype float64. Columns
            0..n_active_features-1 are Bernoulli(0.5) in {0.0, 1.0}; the remaining
            columns are standard Gaussian noise.
        y: Binary target array of shape (n_samples,), dtype int64, equal to the
            XOR (parity) of the active columns.
        gt_indices: Sorted active feature indices, shape (n_active_features,), dtype int64.
    """
    _validate_inputs(n_samples, p_features, n_active_features)
    rng = np.random.default_rng(random_state)

    active = rng.integers(0, 2, size=(n_samples, n_active_features)).astype(np.float64)
    n_noise = p_features - n_active_features
    noise = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_noise))

    x_matrix = np.concatenate([active, noise], axis=1)
    gt_indices = np.arange(n_active_features, dtype=np.int64)

    y = (active.sum(axis=1).astype(np.int64) % 2).astype(np.int64)

    return np.asarray(x_matrix, dtype=np.float64), y, gt_indices


def _default_output_name(n_samples: int, p_features: int, n_active_features: int) -> str:
    return f"xor_parity_dataset({n_samples},{p_features},{n_active_features}).npz"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a 5-way parity (XOR) synthetic dataset and save as .npz"
    )
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--p-features", type=int, default=5000)
    parser.add_argument("--n-active-features", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output .npz path. If omitted, uses "
            "data/xor_parity_dataset(n_samples,p_features,n_active_features).npz"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    x_matrix, y, gt_indices = generate_xor_parity_dataset(
        n_samples=args.n_samples,
        p_features=args.p_features,
        n_active_features=args.n_active_features,
        random_state=args.seed,
    )

    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        out_name = _default_output_name(args.n_samples, args.p_features, args.n_active_features)
        out_path = (Path("data") / out_name).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        X=x_matrix,
        y=y,
        gt_indices=gt_indices,
        active_indices=gt_indices,
        n_samples=np.int64(args.n_samples),
        p_features=np.int64(args.p_features),
        n_active_features=np.int64(args.n_active_features),
        seed=np.int64(args.seed),
    )

    positive_rate = float(np.mean(y))
    print("Saved synthetic dataset:")
    print(f"- path: {out_path}")
    print(f"- X shape: {x_matrix.shape}, dtype={x_matrix.dtype}")
    print(f"- y shape: {y.shape}, dtype={y.dtype}, positive_rate_empirical={positive_rate:.4f}")
    print(f"- gt_indices count: {gt_indices.size}")


if __name__ == "__main__":
    main()
