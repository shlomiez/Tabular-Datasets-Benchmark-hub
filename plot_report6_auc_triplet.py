#!/usr/bin/env python3
"""AUC_all / AUC_AFTER_FS / AUC_gt side by side, per method and cost function, for the Phase 6.x runs.

The 6.x reports plot AUC_AFTER_FS alone (Figure 1, Figure 7) or all three metrics for one cost only
(Figure 6, real data, Cost_1). This script draws the missing comparison from the same outputs:

  auc_triplet_synthetic_<split>.png   rows = track, cols = cost; per method 3 bars (AUC_all, AUC_AFTER_FS, AUC_gt)
  auc_triplet_real_<split>.png        rows = dataset x k, cols = cost; same bars, AUC_Pseudo_GT instead of AUC_gt
  auc_by_cost_synthetic_<split>.png   rows = track, cols = metric; per method one bar per cost
  auc_by_cost_real_<split>.png        rows = dataset x k, cols = metric; same
  auc_triplet_summary.csv             every plotted number (seed mean / std), test and holdout

Methods: Baseline, Random Peeling, SA, GA, Sample STG (6.0.0/6.0.1 runs), STG-MultiCheck and
STG-DualProxy (6.0.2 runs, Madelon and PCMAC/BASEHOCK only). AUC_AFTER_FS uses the strongest of the
three selectors per seed (max over ANOVA / ExtraTrees / LinearSVC), as in Figures 1 and 7.
Data loading reuses build_report_6_0_2 so the numbers match the report tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_report_6_0_2 import PHASE602, REAL, THRESHOLD, TRACKS, _load_seeds  # noqa: E402
from src.hardening import LABEL_SIZE, LEGEND_SIZE, TICK_SIZE, TITLE_SIZE  # noqa: E402
from src.utils import ensure_dir  # noqa: E402

SPLITS = {"holdout": "_holdout", "test": ""}
COSTS = {"legacy": "Legacy (+N)", "v1": "Cost_1 (size-neutral)", "v2": "Cost_2 (size reward)"}
COST_COLORS = {"legacy": "tab:gray", "v1": "tab:blue", "v2": "tab:orange"}
# method -> (short label, run-name suffix holding it)
METHODS = {
    "Baseline": ("Baseline", ""),
    "Random Peeling": ("Peeling", ""),
    "Simulated Annealing": ("SA", ""),
    "Genetic Algorithm": ("GA", ""),
    "Sample STG": ("STG", ""),
    "STG-MultiCheck": ("STG-MC", "_mc"),
    "STG-DualProxy": ("STG-DP", "_dp"),
}
METRICS = (("auc_all", "AUC_all", "0.30"),
           ("fs", "AUC_AFTER_FS (strongest)", "tab:red"),
           ("gt", "AUC_gt", "tab:green"))
MIN_GT = {"synthetic": 0.90, "real": 0.85}


def _per_seed(df: pd.DataFrame, method: str, sfx: str) -> pd.DataFrame:
    d = df.loc[(df["method"] == method) & (df["control_rep"].isna() if "control_rep" in df else True)]
    return d.groupby("seed").agg(auc_all=(f"auc_all{sfx}", "first"), fs=(f"auc_after_fs{sfx}", "max"),
                                 gt=(f"auc_gt_all{sfx}", "first"), n=("dataset_size_n", "first"))


def _collect(stem: str, cost: str, case: str, family: str) -> list[dict]:
    """Rows (method, split, metric mean/std, N) for one track/dataset and cost; empty if the run is missing."""
    main = _load_seeds(f"{stem}_{cost}")
    if main is None:
        return []
    rows = []
    for method, (short, suffix) in METHODS.items():
        df = main if suffix == "" else _load_seeds(f"{stem}_{cost}{suffix}")
        if df is None or method not in set(df["method"]):
            continue
        for split, sfx in SPLITS.items():
            s = _per_seed(df, method, sfx)
            row = {"family": family, "case": case, "cost": cost, "method": method, "short": short, "split": split,
                   "n_seeds": len(s), "N_mean": s["n"].mean()}
            for col, _, _ in METRICS:
                row[f"{col}_mean"], row[f"{col}_std"] = s[col].mean(), s[col].std()
            row["hard"] = bool(row["auc_all_mean"] <= THRESHOLD and row["fs_mean"] <= THRESHOLD
                               and row["gt_mean"] >= MIN_GT[family])
            rows.append(row)
    return rows


def collect() -> pd.DataFrame:
    rows = []
    for track, name in TRACKS.items():
        for cost in COSTS:
            rows += _collect(track, cost, name, "synthetic")
    for ds, name in REAL.items():
        for k in (10, 20):
            for cost in COSTS:
                rows += _collect(f"{ds}_k{k}", cost, f"{name}, Pseudo-GT k = {k}", "real")
    return pd.DataFrame(rows)


def _style(ax, title: str) -> None:
    ax.axhline(THRESHOLD, color="red", ls="--", lw=1.5, alpha=0.7)
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=TITLE_SIZE - 4, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="y", labelsize=TICK_SIZE)


def plot_triplet(df: pd.DataFrame, family: str, split: str, path: Path) -> None:
    d = df.loc[(df["family"] == family) & (df["split"] == split)]
    cases = list(dict.fromkeys(d["case"]))
    costs = [c for c in COSTS if c in set(d["cost"])]
    gt_label = "AUC_gt" if family == "synthetic" else "AUC_Pseudo_GT"
    min_gt = MIN_GT[family]
    fig, axes = plt.subplots(len(cases), len(costs), figsize=(8 * len(costs), 4.6 * len(cases)), sharey=True,
                             squeeze=False)
    for i, case in enumerate(cases):
        for j, cost in enumerate(costs):
            ax = axes[i, j]
            sub = d.loc[(d["case"] == case) & (d["cost"] == cost)].set_index("method")
            if sub.empty:
                ax.set_visible(False)
                continue
            ms = [m for m in METHODS if m in sub.index]
            for mi, m in enumerate(ms):
                r = sub.loc[m]
                for qi, (col, label, color) in enumerate(METRICS):
                    ax.bar(mi + (qi - 1) * 0.27, r[f"{col}_mean"], 0.25, yerr=r[f"{col}_std"], color=color,
                           capsize=2, error_kw={"lw": 1}, label=(gt_label if col == "gt" else label) if mi == 0 else None)
                ax.text(mi, 0.03, f"N={r['N_mean']:.0f}", ha="center", fontsize=LEGEND_SIZE - 3)
                if r["hard"]:
                    ax.text(mi, 1.0, "Hard", ha="center", fontsize=LEGEND_SIZE - 2, color="red", fontweight="bold")
            ax.axhline(min_gt, color="tab:green", ls=":", lw=1.5, alpha=0.8)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([METHODS[m][0] for m in ms], fontsize=TICK_SIZE - 1)
            _style(ax, f"{case}\n{COSTS[cost]}")
            if j == 0:
                ax.set_ylabel(f"AUC ({split})", fontsize=LABEL_SIZE)
    handles, labels = next(a for a in axes.ravel() if a.get_visible()).get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=LEGEND_SIZE, frameon=False)
    fig.suptitle(f"AUC_all, AUC_AFTER_FS and {gt_label} per method and cost function ({split} split, mean ± std, "
                 f"3 seeds)\nRed dashed: 0.70 hardness; green dotted: {min_gt:.2f} GT floor; 'Hard' = all three "
                 f"criteria met on seed means", fontsize=TITLE_SIZE - 1, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_by_cost(df: pd.DataFrame, family: str, split: str, path: Path) -> None:
    d = df.loc[(df["family"] == family) & (df["split"] == split)]
    cases = list(dict.fromkeys(d["case"]))
    costs = [c for c in COSTS if c in set(d["cost"])]
    gt_label = "AUC_gt" if family == "synthetic" else "AUC_Pseudo_GT"
    fig, axes = plt.subplots(len(cases), len(METRICS), figsize=(7.5 * len(METRICS), 4.4 * len(cases)), sharey=True,
                             squeeze=False)
    width = 0.8 / len(costs)
    for i, case in enumerate(cases):
        sub = d.loc[d["case"] == case]
        ms = [m for m in METHODS if m in set(sub["method"])]
        for j, (col, label, _) in enumerate(METRICS):
            ax = axes[i, j]
            for ci, cost in enumerate(costs):
                s = sub.loc[sub["cost"] == cost].set_index("method")
                xs = [mi for mi, m in enumerate(ms) if m in s.index]
                vals = [s.loc[ms[x], f"{col}_mean"] for x in xs]
                errs = [s.loc[ms[x], f"{col}_std"] for x in xs]
                ax.bar(np.array(xs) + (ci - (len(costs) - 1) / 2) * width, vals, width * 0.95, yerr=errs,
                       color=COST_COLORS[cost], capsize=2, error_kw={"lw": 1},
                       label=COSTS[cost] if i == 0 and j == 0 else None)
            if col == "gt":
                ax.axhline(MIN_GT[family], color="tab:green", ls=":", lw=1.5, alpha=0.8)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([METHODS[m][0] for m in ms], fontsize=TICK_SIZE - 1)
            _style(ax, f"{case}\n{gt_label if col == 'gt' else label}")
            if j == 0:
                ax.set_ylabel(f"AUC ({split})", fontsize=LABEL_SIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(costs), fontsize=LEGEND_SIZE, frameon=False)
    fig.suptitle(f"Cost-function comparison per method ({split} split, mean ± std, 3 seeds). "
                 f"Red dashed: 0.70 hardness", fontsize=TITLE_SIZE - 1, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(PHASE602 / "report_plots" / "auc_triplet"))
    out = ensure_dir(Path(parser.parse_args().output_dir))
    df = collect()
    df.to_csv(out / "auc_triplet_summary.csv", index=False)
    for split in SPLITS:
        for family in ("synthetic", "real"):
            plot_triplet(df, family, split, out / f"auc_triplet_{family}_{split}.png")
            plot_by_cost(df, family, split, out / f"auc_by_cost_{family}_{split}.png")
    print(f"Wrote {len(df)} rows and 8 figures to {out}")


if __name__ == "__main__":
    main()
