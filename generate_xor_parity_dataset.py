#!/usr/bin/env python3
"""Generate a parity XOR synthetic dataset (STG-style nonlinear baseline).

This script exposes a reusable function:
    generate_xor_parity_dataset(n_samples, p_features, n_active_features, random_state, y_flip_prob)

and a CLI for writing an .npz artifact that is immediately usable with scikit-learn.

Unlike the spiked-covariance and Madelon-like generators, the active features are
NOT shuffled into random column positions: the ground-truth support is fixed at
indices 0..n_active_features-1, matching the track specification. The label is the
parity (XOR) of the active Bernoulli(0.5) features, so any strict subset of the
active features carries zero marginal predictive value -- recovering the full
active set is all-or-nothing.

Every column of X (active and distractor alike) is Bernoulli(0.5) in {0.0, 1.0} --
there is no continuous Gaussian noise anywhere in the matrix. An optional
`y_flip_prob` independently flips the final binary label with that probability,
giving a discrete (label-noise) analogue of the continuous SNR knob used by
generate_linear_snr_dataset.py / generate_spiked_covariance.py: p=0.0 is a
noiseless signal, p=0.5 is pure random noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def _validate_inputs(n_samples: int, p_features: int, n_active_features: int, y_flip_prob: float) -> None:
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")
    if p_features <= 0:
        raise ValueError("p_features must be > 0")
    if n_active_features <= 0:
        raise ValueError("n_active_features must be > 0")
    if n_active_features > p_features:
        raise ValueError("n_active_features must be <= p_features")
    if not (0.0 <= y_flip_prob <= 1.0):
        raise ValueError("y_flip_prob must be in [0.0, 1.0]")


def generate_xor_parity_dataset(
    n_samples: int,
    p_features: int,
    n_active_features: int = 5,
    *,
    random_state: int = 42,
    y_flip_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an n-way parity (XOR) dataset for feature selection.

    Args:
        n_samples: Number of observations.
        p_features: Total number of observed features.
        n_active_features: Number of active Bernoulli(0.5) features whose XOR
            defines the label. Fixed at column indices 0..n_active_features-1.
        random_state: Seed for reproducibility.
        y_flip_prob: Probability of independently flipping the true parity label
            for each sample (discrete label-noise / SNR-degradation knob).
            0.0 = noiseless signal, 0.5 = pure random noise.

    Returns:
        X: Feature matrix of shape (n_samples, p_features), dtype float64. Every
            column (active and distractor alike) is Bernoulli(0.5) in {0.0, 1.0} --
            no continuous noise anywhere in the matrix.
        y: Binary target array of shape (n_samples,), dtype int64, equal to the
            XOR (parity) of the active columns, with each label independently
            flipped with probability y_flip_prob.
        gt_indices: Sorted active feature indices, shape (n_active_features,), dtype int64.
    """
    _validate_inputs(n_samples, p_features, n_active_features, y_flip_prob)
    rng = np.random.default_rng(random_state)

    x_matrix = rng.integers(0, 2, size=(n_samples, p_features)).astype(np.float64)
    gt_indices = np.arange(n_active_features, dtype=np.int64)
    active = x_matrix[:, gt_indices]

    y = (active.sum(axis=1).astype(np.int64) % 2).astype(np.int64)

    if y_flip_prob > 0.0:
        flip_mask = rng.random(n_samples) < y_flip_prob
        y = np.where(flip_mask, 1 - y, y).astype(np.int64)

    return np.asarray(x_matrix, dtype=np.float64), y, gt_indices


def _default_output_name(n_samples: int, p_features: int, n_active_features: int, y_flip_prob: float) -> str:
    if y_flip_prob > 0.0:
        return f"xor_parity_dataset({n_samples},{p_features},{n_active_features},yflip{y_flip_prob:g}).npz"
    return f"xor_parity_dataset({n_samples},{p_features},{n_active_features}).npz"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a pure-binary parity (XOR) synthetic dataset and save as .npz"
    )
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--p-features", type=int, default=5000)
    parser.add_argument("--n-active-features", type=int, default=5)
    parser.add_argument("--y-flip-prob", type=float, default=0.0, help="Label-flip probability in [0.0, 1.0]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output .npz path. If omitted, uses "
            "data/xor_parity_dataset(n_samples,p_features,n_active_features[,yflip]).npz"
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
        y_flip_prob=args.y_flip_prob,
    )

    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        out_name = _default_output_name(args.n_samples, args.p_features, args.n_active_features, args.y_flip_prob)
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
        y_flip_prob=np.float64(args.y_flip_prob),
        seed=np.int64(args.seed),
    )

    positive_rate = float(np.mean(y))
    print("Saved synthetic dataset:")
    print(f"- path: {out_path}")
    print(f"- X shape: {x_matrix.shape}, dtype={x_matrix.dtype}")
    print(f"- y shape: {y.shape}, dtype={y.dtype}, positive_rate_empirical={positive_rate:.4f}")
    print(f"- gt_indices count: {gt_indices.size}")
    print(f"- y_flip_prob: {args.y_flip_prob:.4f}")


if __name__ == "__main__":
    main()
