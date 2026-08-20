#!/usr/bin/env python3
"""Generate the Madelon-like dataset used in the hardening experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generate_madelon_like_dataset import generate_madelon_like_dataset


def _default_output_name(n_samples: int, n_features: int, n_active_features: int) -> str:
    return f"madelon_like_dataset({n_samples},{n_features},{n_active_features}).npz"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Madelon-like dataset with informative, redundant, repeated, and noise blocks."
    )
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--n-features", type=int, default=5000)
    parser.add_argument("--n-informative", type=int, default=5)
    parser.add_argument("--n-redundant", type=int, default=20)
    parser.add_argument("--n-repeated", type=int, default=25)
    parser.add_argument("--n-classes", type=int, default=2)
    parser.add_argument("--n-clusters-per-class", type=int, default=2)
    parser.add_argument("--class-sep", type=float, default=1.0)
    parser.add_argument("--flip-y", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Destination .npz file. Defaults to data/madelon_like_dataset(n,p,active).npz",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    x_matrix, y, gt_indices, informative_indices, redundant_indices, repeated_indices = generate_madelon_like_dataset(
        n_samples=args.n_samples,
        n_features=args.n_features,
        n_informative=args.n_informative,
        n_redundant=args.n_redundant,
        n_repeated=args.n_repeated,
        n_classes=args.n_classes,
        n_clusters_per_class=args.n_clusters_per_class,
        class_sep=args.class_sep,
        flip_y=args.flip_y,
        random_state=args.seed,
    )
    active_indices = gt_indices

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        output_path = (Path("data") / _default_output_name(args.n_samples, args.n_features, active_indices.size)).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        X=x_matrix,
        y=y,
        gt_indices=gt_indices,
        informative_indices=informative_indices,
        redundant_indices=redundant_indices,
        repeated_indices=repeated_indices,
        active_indices=active_indices,
        n_samples=np.int64(args.n_samples),
        n_features=np.int64(args.n_features),
        n_informative=np.int64(args.n_informative),
        n_redundant=np.int64(args.n_redundant),
        n_repeated=np.int64(args.n_repeated),
        n_active_features=np.int64(active_indices.size),
        n_classes=np.int64(args.n_classes),
        n_clusters_per_class=np.int64(args.n_clusters_per_class),
        class_sep=np.float64(args.class_sep),
        flip_y=np.float64(args.flip_y),
        seed=np.int64(args.seed),
    )

    class_counts = np.bincount(y)
    class_distribution = ", ".join(f"{cls}: {count / y.size:.4f}" for cls, count in enumerate(class_counts))

    print("Saved Madelon-like dataset:")
    print(f"- path: {output_path}")
    print(f"- X shape: {x_matrix.shape}, dtype={x_matrix.dtype}")
    print(f"- y shape: {y.shape}, dtype={y.dtype}, class_distribution={{{class_distribution}}}")
    print(f"- informative features: {informative_indices.size}")
    print(f"- redundant features: {redundant_indices.size}")
    print(f"- repeated features: {repeated_indices.size}")
    print(f"- active feature count: {active_indices.size}")


if __name__ == "__main__":
    main()
