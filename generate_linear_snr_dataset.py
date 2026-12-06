#!/usr/bin/env python3
"""Generate a plain linear-Gaussian SNR-controlled synthetic dataset (Wainwright Lasso baseline).

Unlike generate_spiked_covariance.py (which builds a latent spike/factor covariance
structure), this generator is the direct linear probe: iid Gaussian features, a literal
sparse coefficient vector beta*, additive Gaussian noise scaled to hit a target SNR, and a
median-threshold binarization that guarantees an exactly-balanced label.

This script exposes a reusable function:
    generate_linear_snr_dataset(n_samples, p_features, n_active_features, snr, random_state)

and a CLI for writing an .npz artifact that is immediately usable with scikit-learn.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def _validate_inputs(n_samples: int, p_features: int, n_active_features: int, snr: float) -> None:
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")
    if n_samples % 2 != 0:
        raise ValueError("n_samples must be even to guarantee an exact median-split balance")
    if p_features <= 0:
        raise ValueError("p_features must be > 0")
    if n_active_features <= 0:
        raise ValueError("n_active_features must be > 0")
    if n_active_features > p_features:
        raise ValueError("n_active_features must be <= p_features")
    if snr <= 0:
        raise ValueError("snr must be > 0")


def generate_linear_snr_dataset(
    n_samples: int,
    p_features: int,
    n_active_features: int,
    snr: float,
    *,
    random_state: int = 42,
    signed_beta: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a sparse-linear, SNR-controlled dataset for feature selection.

    Steps:
        1. X_ij ~ N(0, 1) iid.
        2. beta*_j = 1.0 for j in the first n_active_features (randomly chosen) GT indices, else 0.
           With signed_beta=True, beta*_j is instead drawn uniformly from {-1, +1} (STG paper,
           Yamada et al. 2020), breaking the all-positive symmetry.
        3. y* = X @ beta* + w, w ~ N(0, sigma^2), sigma = std(X @ beta*) / snr.
        4. y = 1{y* >= median(y*)} -- exactly balanced since n_samples is even and y* is continuous.

    Args:
        n_samples: Number of observations (must be even for an exact median-split balance).
        p_features: Total number of observed features.
        n_active_features: Number of active ground-truth features (beta*_j = 1.0).
        snr: Desired linear-scale signal-to-noise ratio, std(signal) / std(noise).
        random_state: Seed for reproducibility.
        signed_beta: Draw active coefficients from {-1, +1} instead of all +1.

    Returns:
        X: Feature matrix of shape (n_samples, p_features), dtype float64.
        y: Binary target array of shape (n_samples,), dtype int64, exactly balanced.
        gt_indices: Sorted active feature indices, shape (n_active_features,), dtype int64.
    """
    _validate_inputs(n_samples, p_features, n_active_features, snr)
    rng = np.random.default_rng(random_state)

    x_matrix = rng.normal(loc=0.0, scale=1.0, size=(n_samples, p_features))

    gt_indices = np.sort(rng.choice(p_features, size=n_active_features, replace=False))
    beta = np.zeros(p_features, dtype=np.float64)
    # The sign draw happens after X and gt_indices so signed_beta=False reproduces the
    # historical (all +1) datasets exactly; the noise draw below shifts only when signed.
    beta[gt_indices] = rng.choice([-1.0, 1.0], size=n_active_features) if signed_beta else 1.0

    signal = x_matrix @ beta
    signal_std = float(np.std(signal))
    if signal_std <= 0.0:
        raise ValueError("Degenerate signal (std=0). Increase n_active_features or n_samples.")
    sigma = signal_std / snr

    noise = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    y_star = signal + sigma * noise

    median = float(np.median(y_star))
    y = (y_star >= median).astype(np.int64)

    return np.asarray(x_matrix, dtype=np.float64), np.asarray(y, dtype=np.int64), np.asarray(gt_indices, dtype=np.int64)


def _default_output_name(n_samples: int, p_features: int, n_active_features: int, snr: float) -> str:
    return f"linear_snr_dataset({n_samples},{p_features},{n_active_features},snr{snr:g}).npz"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a linear-Gaussian SNR-controlled synthetic dataset and save as .npz")
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--p-features", type=int, default=5000)
    parser.add_argument("--n-active-features", type=int, default=5)
    parser.add_argument("--snr", type=float, default=1.0, help="Linear-scale SNR, must be > 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--signed-beta",
        action="store_true",
        help="Draw active coefficients uniformly from {-1, +1} (STG-style) instead of all +1.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output .npz path. If omitted, uses "
            "data/linear_snr_dataset(n_samples,p_features,n_active_features,snr).npz"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    x_matrix, y, gt_indices = generate_linear_snr_dataset(
        n_samples=args.n_samples,
        p_features=args.p_features,
        n_active_features=args.n_active_features,
        snr=args.snr,
        random_state=args.seed,
        signed_beta=args.signed_beta,
    )

    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        out_name = _default_output_name(args.n_samples, args.p_features, args.n_active_features, args.snr)
        out_path = (Path("data") / out_name).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        X=x_matrix,
        y=y,
        gt_indices=gt_indices,
        snr=np.float64(args.snr),
        n_samples=np.int64(args.n_samples),
        p_features=np.int64(args.p_features),
        n_active_features=np.int64(args.n_active_features),
        seed=np.int64(args.seed),
    )

    positive_count = int(np.sum(y == 1))
    negative_count = int(np.sum(y == 0))

    print("Saved synthetic dataset:")
    print(f"- path: {out_path}")
    print(f"- X shape: {x_matrix.shape}, dtype={x_matrix.dtype}")
    print(f"- y shape: {y.shape}, dtype={y.dtype}, positives={positive_count}, negatives={negative_count}")
    print(f"- gt_indices ({gt_indices.size}): {gt_indices.tolist()}")
    print(f"- requested snr: {args.snr:.6f}")


if __name__ == "__main__":
    main()
