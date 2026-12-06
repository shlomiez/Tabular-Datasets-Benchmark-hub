#!/usr/bin/env python3
"""Build Report 6.0.2: Report 6.0.1 plus the in-loop proxy-gap experiment (STG-DualProxy).

New Phase 6.0.2 runs (output/phase_6_0_2/, run_phase602.sh), STG only + 20 size-matched controls:
  model2_{v1,v2,legacy}_{dp,mc}/seed*/                 Madelon
  {pcmac,basehock}_k{10,20}_{v1,legacy}_{dp,mc}/seed*/ real data
  dp = STG-DualProxy (soft ANOVA + soft L1-LinearSVC surrogate, 3-selector true-cost check)
  mc = STG-MultiCheck (ablation: original soft-ANOVA surrogate, 3-selector true-cost check)
Everything below is reused from Report 6.0.1.

Inputs. Phase 6.0.0 runs (output/phase_6_0_0/, reused unchanged):
  {model1,model2}_{v1,v2}/seed*/<run>/        Part A (Cost_1 and Cost_2)
  calibration/{model1,model2}_lambda*/<run>/   Cost_2 lambda calibration (seed 41)
  madelon_grid/{core,secondary}/*.csv          Part B
  {relathe,pcmac,basehock}_k{10,20}_v1/seed*/  Part C
New Phase 6.0.1 runs (output/phase_6_0_1/, run_phase601.sh):
  {model1,model2,model3}_legacy/seed*/         legacy cost, all methods incl. Sample STG
  model3_{v1,v2}/seed*/                        Model 3 with Cost_1 / Cost_2
  {relathe,pcmac,basehock}_k{10,20}_legacy/    real data, legacy cost
  ../phase_5_0_0/model{1,2,3}/<run>/           Report 5 runs, only to check that the legacy arm reproduces them

Prints the summary tables to stdout and writes the report as Markdown and DOCX (the DOCX is
rendered from the same Markdown with the Report 5.0.0 renderer, so the two cannot drift apart).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from build_report_5_0_0 import _fmt, _fmt_p, _md_table, _render_docx  # noqa: E402
from build_snr_madelon_report import _resolve_run_dir  # noqa: E402
from src.hardening import LABEL_SIZE, LEGEND_SIZE, TICK_SIZE, TITLE_SIZE  # noqa: E402
from src.utils import ensure_dir  # noqa: E402

PHASE = Path("output/phase_6_0_0")
PHASE601 = Path("output/phase_6_0_1")
PHASE602 = Path("output/phase_6_0_2")
PHASE5 = Path("output/phase_5_0_0")
RESULTS = "phase_6_0_0_results_per_seed.csv"
THRESHOLD = 0.70
SPLITS = (("test", ""), ("holdout", "_holdout"))
TRACKS = {"model1": "Model 1 (Spiked Covariance)", "model2": "Model 2 (Madelon)", "model3": "Model 3 (Sparse Linear)"}
REAL = {"relathe": "RELATHE", "pcmac": "PCMAC", "basehock": "BASEHOCK"}
COSTS = {"legacy": "Legacy cost (+N)", "v1": "Cost_1 (size-neutral)", "v2": "Cost_2 (size reward)"}
SHORT = {"Simulated Annealing": "SA", "Genetic Algorithm": "GA", "Sample STG": "STG"}
# Raw method name -> (label, color, hatch). Controls reuse their method's color, hatched.
METHODS = {
    "Baseline": ("Baseline (Full N)", "tab:green", ""),
    "Random Peeling": ("Random Peeling", "tab:purple", ""),
    "Peeling Control": ("Peeling Control", "tab:purple", "//"),
    "Simulated Annealing": ("SA", "tab:orange", ""),
    "SA Control": ("SA Control", "tab:orange", "//"),
    "Genetic Algorithm": ("GA", "tab:blue", ""),
    "GA Control": ("GA Control", "tab:blue", "//"),
    "Sample STG": ("Sample STG (new)", "tab:red", ""),
    "STG Control": ("STG Control", "tab:red", "//"),
    "STG-MultiCheck": ("STG-MultiCheck (ablation)", "tab:pink", ""),
    "STG-MC Control": ("STG-MC Control", "tab:pink", "//"),
    "STG-DualProxy": ("STG-DualProxy (new)", "tab:brown", ""),
    "STG-DP Control": ("STG-DP Control", "tab:brown", "//"),
}
PAIRS = (
    ("Random Peeling", "Peeling Control", "Peeling"),
    ("Simulated Annealing", "SA Control", "SA"),
    ("Genetic Algorithm", "GA Control", "GA"),
    ("Sample STG", "STG Control", "STG"),
    ("STG-MultiCheck", "STG-MC Control", "STG-MC"),
    ("STG-DualProxy", "STG-DP Control", "STG-DP"),
)
# Phase 6.0.2 STG variants: tag -> (method, control short name, label).
VARIANTS = {"base": ("Sample STG", "STG", "STG (6.0.1)"),
            "mc": ("STG-MultiCheck", "STG-MC", "STG-MultiCheck"),
            "dp": ("STG-DualProxy", "STG-DP", "STG-DualProxy")}
# Proxy-gap cases: (track, k or None, cost).
GAP_CASES = ([("model2", None, c) for c in ("v1", "v2", "legacy")]
             + [(d, k, c) for d in ("pcmac", "basehock") for k in (10, 20) for c in ("v1", "legacy")])
GAP_NAMES = {"model2": "Madelon", "pcmac": "PCMAC", "basehock": "BASEHOCK"}
GRID_KEYS = ["factor", "class_sep", "n_informative", "n_redundant", "n_clusters_per_class", "flip_y",
             "n_features", "n_pool"]
AUC_ALL = r"\mathrm{AUC}_{\mathrm{all}}"
AUC_GT = r"\mathrm{AUC}_{\mathrm{gt}}"
AUC_FS = r"\mathrm{AUC}_{\mathrm{AFTER\_FS}}"
AUC_PGT = r"\mathrm{AUC}_{\mathrm{Pseudo\_GT}}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Report 6.0.2.")
    parser.add_argument("--markdown-output", default="reports/generating_hard_dataset_report_6_0_2.md")
    parser.add_argument("--docx-output", default="reports/generating_hard_dataset_report_6_0_2.docx")
    return parser.parse_args()


# ----------------------------------------------------------------------------- loading


def _root(name: str) -> Path:
    """Phase 6.0.2 / 6.0.1 runs live in their own trees; everything else is reused from Phase 6.0.0."""
    for phase in (PHASE602, PHASE601):
        if (phase / name).exists():
            return phase / name
    return PHASE / name


def _load_seeds(name: str, file: str = RESULTS) -> pd.DataFrame | None:
    root = _root(name)
    if not root.exists():
        return None
    frames = []
    for seed_dir in sorted(root.glob("seed*")):
        try:
            frames.append(pd.read_csv(_resolve_run_dir(seed_dir, file) / file))
        except FileNotFoundError:
            continue
    return pd.concat(frames, ignore_index=True) if frames else None


def _load_config(name: str) -> dict:
    seed_dir = sorted(_root(name).glob("seed*"))[0]
    with (_resolve_run_dir(seed_dir, RESULTS) / "config.json").open() as handle:
        return json.load(handle)


def _load_phase5(track: str) -> pd.DataFrame:
    run = _resolve_run_dir(PHASE5 / track, "phase_5_0_0_results_per_seed.csv")
    return pd.read_csv(run / "phase_5_0_0_results_per_seed.csv")


# ----------------------------------------------------------------------------- summaries


def _collapse_controls(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes("number").columns.difference(["seed", "control_rep"])
    return df.groupby(["method", "seed", "fs_selector"], as_index=False)[list(numeric)].mean()


def _summarize(df: pd.DataFrame, min_gt: float) -> pd.DataFrame:
    """Seed-averaged winner selector per method and split (Report 4/5 rule), both splits in one row."""
    df = _collapse_controls(df)
    out = None
    for split, sfx in SPLITS:
        shared_cols = ["dataset_size_n", f"auc_all{sfx}", f"auc_gt_all{sfx}"]
        shared = df.groupby(["method", "seed"])[shared_cols].first().groupby("method").agg(["mean", "std"])
        shared.columns = [f"{c}_{s}" for c, s in shared.columns]
        per_sel = df.groupby(["method", "fs_selector"])[[f"auc_after_fs{sfx}", "recall_fs"]].agg(["mean", "std"])
        per_sel.columns = [f"{c}_{s}" for c, s in per_sel.columns]
        per_sel = per_sel.reset_index()
        win = per_sel.loc[per_sel.groupby("method")[f"auc_after_fs{sfx}_mean"].idxmax()]
        win = win.rename(columns={"fs_selector": f"fs_selector{sfx}", "recall_fs_mean": f"recall_fs{sfx}_mean",
                                  "recall_fs_std": f"recall_fs{sfx}_std"})
        part = win.merge(shared.reset_index(), on="method")
        part[f"hard{sfx}"] = ((part[f"auc_all{sfx}_mean"] <= THRESHOLD) & (part[f"auc_after_fs{sfx}_mean"] <= THRESHOLD)
                              & (part[f"auc_gt_all{sfx}_mean"] >= min_gt))
        if out is None:
            out = part
        else:
            out = out.merge(part.drop(columns=[c for c in part.columns if c.startswith("dataset_size_n")]), on="method")
    order = {m: i for i, m in enumerate(METHODS)}
    return out.sort_values("method", key=lambda s: s.map(order)).reset_index(drop=True)


def _strongest(df: pd.DataFrame, sfx: str) -> pd.DataFrame:
    df = df.copy()
    df["control_rep"] = df["control_rep"].fillna(-1) if "control_rep" in df else -1
    return df.groupby(["method", "seed", "control_rep"], as_index=False)[f"auc_after_fs{sfx}"].max().rename(
        columns={f"auc_after_fs{sfx}": "auc"})


def _tests(df: pd.DataFrame) -> pd.DataFrame:
    """Method vs. its size-matched control (strongest-selector AUC_AFTER_FS), per split: per-seed
    empirical p = (1 + #{ctrl <= opt}) / (R + 1), Fisher-combined over seeds (Report 5 protocol)."""
    rows = []
    for split, sfx in SPLITS:
        best = _strongest(df, sfx)
        base = best.loc[best["method"] == "Baseline", "auc"].mean()
        for opt, ctrl, short in PAIRS:
            o = best.loc[best["method"] == opt].set_index("seed")["auc"]
            c = best.loc[best["method"] == ctrl]
            if o.empty or c.empty:
                continue
            ps, ctrl_means = [], []
            for seed, val in o.items():
                arr = c.loc[c["seed"] == seed, "auc"].to_numpy()
                ps.append((1 + np.sum(arr <= val)) / (arr.size + 1))
                ctrl_means.append(arr.mean())
            opt_mean, ctrl_mean = float(o.mean()), float(np.mean(ctrl_means))
            total = base - opt_mean
            rows.append({"split": split, "optimizer": short, "method": opt, "auc_base": base, "auc_opt": opt_mean,
                         "auc_ctrl": ctrl_mean, "delta": opt_mean - ctrl_mean, "per_seed_p": ps,
                         "fisher_p": float(stats.combine_pvalues(ps, method="fisher").pvalue),
                         "selection_share": (ctrl_mean - opt_mean) / total if total > 0 else np.nan})
    return pd.DataFrame(rows)


def _verdict(tests: pd.DataFrame, short: str) -> str:
    t = tests.set_index(["split", "optimizer"])
    if ("holdout", short) not in t.index:
        return "n/a"
    hold, test = t.loc[("holdout", short)], t.loc[("test", short)]
    if hold["delta"] < 0 and hold["fisher_p"] < 0.05:
        return "adversarial"
    if test["delta"] < 0 and test["fisher_p"] < 0.05:
        return "test-only"
    return "size"


# ----------------------------------------------------------------------------- tables


def _method_table(summary: pd.DataFrame, gt_label: str = "AUC_gt") -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        label = METHODS[r["method"]][0]
        rows.append({
            "Method": f"**{label}**" if r["method"] == "Baseline" else label,
            "N": _fmt(r["dataset_size_n_mean"], r["dataset_size_n_std"], 0),
            "AUC_all (test)": _fmt(r["auc_all_mean"], r["auc_all_std"]),
            f"{gt_label} (test)": _fmt(r["auc_gt_all_mean"], r["auc_gt_all_std"]),
            "AUC_AFTER_FS (test)": f"{_fmt(r['auc_after_fs_mean'], r['auc_after_fs_std'])} ({r['fs_selector']})",
            "AUC_all (holdout)": _fmt(r["auc_all_holdout_mean"], r["auc_all_holdout_std"]),
            f"{gt_label} (holdout)": _fmt(r["auc_gt_all_holdout_mean"], r["auc_gt_all_holdout_std"]),
            "AUC_AFTER_FS (holdout)": _fmt(r["auc_after_fs_holdout_mean"], r["auc_after_fs_holdout_std"]),
            "Hard test / holdout": f"{'Yes' if r['hard'] else 'No'} / {'Yes' if r['hard_holdout'] else 'No'}",
        })
    return pd.DataFrame(rows)


def _test_table(blocks: list[tuple[str, str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for track, cost, tests in blocks:
        for short in [p[2] for p in PAIRS]:
            sub = tests.loc[tests["optimizer"] == short].set_index("split")
            if sub.empty:
                continue
            te, ho = sub.loc["test"], sub.loc["holdout"]
            rows.append({
                "Track": track, "Cost": cost, "Method": short,
                "AUC_FS opt / ctrl (holdout)": f"{ho['auc_opt']:.3f} / {ho['auc_ctrl']:.3f}",
                "Delta (holdout)": f"{ho['delta']:+.3f}",
                "Fisher p test": _fmt_p(te["fisher_p"]),
                "Fisher p holdout": _fmt_p(ho["fisher_p"]),
                "Selection share (holdout)": "n/a" if pd.isna(ho["selection_share"]) else f"{ho['selection_share']:.0%}",
                "Verdict": _verdict(tests, short),
            })
    return pd.DataFrame(rows)


def _n_and_hard(df: pd.DataFrame, method: str, min_gt: float) -> dict:
    s = _summarize(df, min_gt).set_index("method")
    if method not in s.index:
        return {}
    r = s.loc[method]
    return {"N": r["dataset_size_n_mean"], "N_std": r["dataset_size_n_std"], "fs_hold": r["auc_after_fs_holdout_mean"],
            "fs_test": r["auc_after_fs_mean"], "gt_hold": r["auc_gt_all_holdout_mean"], "hard": r["hard"],
            "hard_hold": r["hard_holdout"]}


# ----------------------------------------------------------------------------- plots


def _bar_panel(ax, df: pd.DataFrame, sfx: str, title: str) -> None:
    best = _strongest(df, sfx)
    per = best.groupby(["method", "seed"])["auc"].mean().groupby("method").agg(["mean", "std"])
    n = df.groupby(["method", "seed"])["dataset_size_n"].first().groupby("method").mean()
    base = per.loc["Baseline", "mean"]
    ax.axhline(base, color="tab:green", lw=2.5, label="Baseline (full pool)")
    ax.axhline(THRESHOLD, color="red", ls="--", lw=1.5, alpha=0.7, label="0.70 hardness threshold")
    x = 0
    ticks, labels = [], []
    for opt, ctrl, short in PAIRS:
        if opt not in per.index:
            continue
        for j, m in enumerate((opt, ctrl)):
            _, color, hatch = METHODS[m]
            v, e = per.loc[m, "mean"], per.loc[m, "std"]
            ax.bar(x + j * 0.42, v, width=0.4, yerr=e, color=color, alpha=0.85 if not hatch else 0.3, hatch=hatch,
                   edgecolor=color, capsize=3, label=("method mask" if hatch == "" else "size-matched control")
                   if short == "Peeling" else None)
            ax.text(x + j * 0.42, v + e + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=LEGEND_SIZE - 2)
        ax.text(x + 0.21, 0.04, f"N={n[opt]:.0f}", ha="center", fontsize=LEGEND_SIZE - 1, color="black")
        ticks.append(x + 0.21)
        labels.append(short)
        x += 1.2
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=TICK_SIZE)
    ax.set_ylim(0.0, 1.08)
    ax.set_title(title, fontsize=TITLE_SIZE - 3, fontweight="bold")
    ax.tick_params(axis="y", labelsize=TICK_SIZE)
    ax.grid(True, axis="y", alpha=0.3)


def _plot_partA(frames: dict, path: Path) -> None:
    fig, axes = plt.subplots(len(TRACKS), len(COSTS), figsize=(22, 5 * len(TRACKS)), sharey=True, squeeze=False)
    for i, track in enumerate(TRACKS):
        for j, cost in enumerate(COSTS):
            if (track, cost) not in frames:
                axes[i, j].set_visible(False)
                continue
            _bar_panel(axes[i, j], frames[(track, cost)], "_holdout", f"{TRACKS[track]}\n{COSTS[cost]}")
            if j == 0:
                axes[i, j].set_ylabel("AUC_AFTER_FS, strongest selector\n(holdout)", fontsize=LABEL_SIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[:4], labels[:4], loc="lower center", ncol=4, fontsize=LEGEND_SIZE, frameon=False)
    fig.suptitle("Part A: method masks vs. size-matched random masks on the unseen holdout split",
                 fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_cost_n(cost_rows: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, len(TRACKS), figsize=(7.5 * len(TRACKS), 5.5), sharey=True)
    colors = {"legacy": "0.6", "v1": "tab:cyan", "v2": "tab:olive"}
    for ax, track in zip(axes, TRACKS):
        sub = cost_rows.loc[cost_rows["track"] == track]
        methods = [m for m in ("Simulated Annealing", "Genetic Algorithm", "Sample STG") if m in set(sub["method"])]
        for i, m in enumerate(methods):
            for j, cost in enumerate(COSTS):
                r = sub.loc[(sub["method"] == m) & (sub["cost"] == cost)]
                if r.empty:
                    continue
                v, e = float(r["N"].iloc[0]), float(r["N_std"].fillna(0).iloc[0])
                ax.bar(i + (j - 1) * 0.27, v, width=0.25, yerr=e, color=colors[cost], capsize=3,
                       label=COSTS[cost])
                ax.text(i + (j - 1) * 0.27, v + e + 3, f"{v:.0f}", ha="center", fontsize=LEGEND_SIZE - 1)
        ax.axhline(50, color="gray", ls=":", lw=1.5, label="N = 50 floor")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHODS[m][0] for m in methods], fontsize=TICK_SIZE)
        ax.set_title(TRACKS[track], fontsize=TITLE_SIZE - 2, fontweight="bold")
        ax.tick_params(axis="y", labelsize=TICK_SIZE)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Kept samples N (mean ± std, 3 seeds)", fontsize=LABEL_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(uniq.values(), uniq.keys(), fontsize=LEGEND_SIZE, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Sample-size collapse: kept N under the three cost functions", fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_stg_curve(hist: pd.DataFrame, title: str, path: Path) -> None:
    sur = hist.loc[hist["source"] == "surrogate"].sort_values("step")
    true = hist.loc[hist["source"] == "threshold"].sort_values("step")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    for col, tcol, label, color in (("s_auc_fs", "true_auc_after_fs", "AUC_AFTER_FS", "tab:red"),
                                    ("s_auc_gt", "true_auc_gt", "AUC_gt", "tab:green"),
                                    ("s_auc_all", "true_auc_all", "AUC_all", "tab:gray")):
        ax.plot(sur["step"], sur[col].rolling(5, min_periods=1).mean(), color=color, lw=3, ls="--",
                label=f"{label} surrogate (kernel ridge)")
        ax.plot(true["step"], true[tcol], color=color, lw=0, marker="o", ms=8, label=f"{label} true (ExtraTrees)")
    ax.axhline(THRESHOLD, color="red", ls=":", lw=1.5)
    ax.axhline(0.90, color="green", ls=":", lw=1.5)
    ax.set_xlabel("Gradient step", fontsize=LABEL_SIZE)
    ax.set_ylabel("AUC on the test split", fontsize=LABEL_SIZE)
    ax.legend(fontsize=LEGEND_SIZE - 1, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.set_title("Surrogate vs. true AUC during training", fontsize=TITLE_SIZE - 2, fontweight="bold")
    ax = axes[1]
    ax.plot(sur["step"], sur["expected_n"], color="tab:red", lw=3, label="E[N] = sum of P(z_i > 0)")
    ax.plot(sur["step"], sur["mask_n"], color="black", lw=2, ls="--", label="mask N (mu_i > 0)")
    ax.axhline(50, color="gray", ls=":", lw=1.5, label="N = 50 floor")
    ax.set_xlabel("Gradient step", fontsize=LABEL_SIZE)
    ax.set_ylabel("Kept samples", fontsize=LABEL_SIZE)
    ax.legend(fontsize=LEGEND_SIZE)
    ax.set_title("Gate openness", fontsize=TITLE_SIZE - 2, fontweight="bold")
    for a in axes:
        a.grid(True, alpha=0.3)
        a.tick_params(labelsize=TICK_SIZE)
    fig.suptitle(title, fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grid_cells(grid: pd.DataFrame) -> pd.DataFrame:
    """One row per (cell, seed): baseline metrics and whether any hardening method is Hard."""
    g = grid.drop_duplicates(GRID_KEYS + ["seed", "method", "fs_selector"]).copy()
    keys = GRID_KEYS + ["seed", "method"]
    agg = g.groupby(keys).agg(auc_all=("auc_all", "first"), auc_gt=("auc_gt_all", "first"),
                              fs=("auc_after_fs", "max"), auc_all_h=("auc_all_holdout", "first"),
                              auc_gt_h=("auc_gt_all_holdout", "first"), fs_h=("auc_after_fs_holdout", "max"),
                              n=("dataset_size_n", "first")).reset_index()
    agg["hard_t"] = (agg["auc_all"] <= THRESHOLD) & (agg["fs"] <= THRESHOLD) & (agg["auc_gt"] >= 0.90)
    agg["hard_h"] = (agg["auc_all_h"] <= THRESHOLD) & (agg["fs_h"] <= THRESHOLD) & (agg["auc_gt_h"] >= 0.90)
    base = agg.loc[agg["method"] == "Baseline"].drop(columns="method").set_index(GRID_KEYS + ["seed"])
    hard = agg.loc[agg["method"] != "Baseline"]
    best = hard.groupby(GRID_KEYS + ["seed"]).agg(any_hard_t=("hard_t", "any"), any_hard_h=("hard_h", "any"),
                                                   best_fs_h=("fs_h", "min"))
    stg = hard.loc[hard["method"] == "Sample STG"].set_index(GRID_KEYS + ["seed"])
    ga = hard.loc[hard["method"] == "Genetic Algorithm"].set_index(GRID_KEYS + ["seed"])
    out = base.join(best)
    out["stg_hard_t"], out["ga_hard_t"] = stg["hard_t"], ga["hard_t"]
    out["stg_hard_h"], out["ga_hard_h"] = stg["hard_h"], ga["hard_h"]
    out["stg_n"], out["ga_n"] = stg["n"], ga["n"]
    return out.reset_index()


def _regime(r: pd.Series) -> str:
    if r["auc_gt"] < 0.90:
        return "W"  # GT oracle too weak at full N
    if r["auc_all"] <= THRESHOLD and r["fs"] <= THRESHOLD:
        return "T"  # already hard (trivial)
    if r["any_hard_t"] >= 2 / 3:
        return "A"  # adversarial window: hardening works
    return "R"  # resistant


def _grid_cell_means(cells: pd.DataFrame) -> pd.DataFrame:
    num = ["auc_all", "auc_gt", "fs", "auc_all_h", "fs_h", "best_fs_h", "any_hard_t", "any_hard_h",
           "stg_hard_t", "ga_hard_t", "stg_hard_h", "ga_hard_h", "stg_n", "ga_n"]
    c = cells.copy()
    c[num] = c[num].astype(float)
    m = c.groupby(GRID_KEYS)[num].mean().reset_index()
    m["regime"] = m.apply(_regime, axis=1)
    return m


def _plot_phase(core: pd.DataFrame, path: Path) -> None:
    seps = sorted(core["class_sep"].unique())
    infs = sorted(core["n_informative"].unique())
    panels = (("fs", "Baseline AUC_AFTER_FS (strongest, test)", "Blues", (0.5, 1.0)),
              ("auc_gt", "Baseline AUC_gt (oracle, test)", "Greens", (0.5, 1.0)),
              ("best_fs_h", "Best hardened AUC_AFTER_FS (holdout)", "Blues", (0.5, 1.0)),
              ("any_hard_t", "Hardening success rate (test) + regime", "Purples", (0.0, 1.0)))
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    for ax, (col, title, cmap, (vmin, vmax)) in zip(axes.ravel(), panels):
        mat = core.pivot(index="n_informative", columns="class_sep", values=col).loc[infs, seps].to_numpy()
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        for i, ninf in enumerate(infs):
            for j, sep in enumerate(seps):
                v = mat[i, j]
                text = f"{v:.2f}"
                if col == "any_hard_t":
                    reg = core.loc[(core["n_informative"] == ninf) & (core["class_sep"] == sep), "regime"].iloc[0]
                    text = f"{v:.2f}\n{reg}"
                ax.text(j, i, text, ha="center", va="center", fontsize=LEGEND_SIZE - 1,
                        color="white" if (v - vmin) / (vmax - vmin) > 0.6 else "black")
        ax.set_xticks(range(len(seps)))
        ax.set_xticklabels([f"{s:.1f}" for s in seps], fontsize=TICK_SIZE)
        ax.set_yticks(range(len(infs)))
        ax.set_yticklabels(infs, fontsize=TICK_SIZE)
        ax.set_xlabel("class_sep", fontsize=LABEL_SIZE)
        ax.set_ylabel("n_informative (= |GT| = k)", fontsize=LABEL_SIZE)
        ax.set_title(title, fontsize=TITLE_SIZE - 3, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Part B: Madelon phase diagram (mean of 3 seeds). Regimes: W = GT too weak, T = already hard,\n"
                 "A = adversarial window (hardened on >= 2 of 3 seeds), R = resistant",
                 fontsize=TITLE_SIZE - 1, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_secondary(sec: pd.DataFrame, path: Path) -> None:
    factors = [f for f in ("n_redundant", "n_clusters_per_class", "flip_y", "n_features", "n_pool")
               if f in set(sec["factor"])]
    fig, grid_axes = plt.subplots(2, 3, figsize=(17, 10), sharey=True)
    axes = grid_axes.ravel()[: len(factors)]
    seps = sorted(sec["class_sep"].unique())
    shades = plt.cm.Blues(np.linspace(0.45, 0.95, len(seps)))
    for ax, f in zip(axes, factors):
        sub = sec.loc[sec["factor"] == f]
        for sep, color in zip(seps, shades):
            s = sub.loc[sub["class_sep"] == sep].sort_values(f)
            ax.plot(s[f], s["fs"], color=color, lw=3, ls="--", marker="o", ms=8, label=f"Baseline, sep={sep}")
            ax.plot(s[f], s["best_fs_h"], color=color, lw=3, marker="^", ms=8, label=f"Hardened (holdout), sep={sep}")
        ax.axhline(THRESHOLD, color="red", ls=":", lw=1.5)
        ax.set_xlabel(f, fontsize=LABEL_SIZE)
        ax.set_title(f, fontsize=TITLE_SIZE - 3, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=TICK_SIZE)
        if f in ("n_features", "n_clusters_per_class"):
            ax.set_xscale("log", base=2)
    for ax in grid_axes[:, 0]:
        ax.set_ylabel("AUC_AFTER_FS (strongest selector)", fontsize=LABEL_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_ax = grid_axes.ravel()[-1]
    legend_ax.axis("off")
    legend_ax.legend(handles, labels, loc="center", fontsize=LEGEND_SIZE + 1, frameon=False,
                     title="dashed: Baseline (test)\nsolid: best hardened mask (holdout)", title_fontsize=LEGEND_SIZE + 1)
    fig.suptitle("Part B: one-factor sweeps at n_informative = 10", fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_real(real_frames: dict, path: Path) -> None:
    ks = sorted({k for _, k in real_frames})
    fig, axes = plt.subplots(len(ks), len(REAL), figsize=(6 * len(REAL), 5 * len(ks)), sharey=True, squeeze=False)
    methods = ["Baseline", "Random Peeling", "Simulated Annealing", "Genetic Algorithm", "Sample STG"]
    metrics = (("auc_all_holdout", "AUC_all", "0.35"), ("auc_after_fs_holdout", "AUC_AFTER_FS (strongest)", "0.65"),
               ("auc_gt_all_holdout", "AUC_Pseudo_GT", "tab:green"))
    for i, k in enumerate(ks):
        for j, ds in enumerate(REAL):
            ax = axes[i, j]
            df = real_frames.get((ds, k))
            if df is None:
                ax.set_visible(False)
                continue
            df = df.loc[df["control_rep"].isna()] if "control_rep" in df else df
            per = df.groupby(["method", "seed"]).agg(auc_all_holdout=("auc_all_holdout", "first"),
                                                     auc_after_fs_holdout=("auc_after_fs_holdout", "max"),
                                                     auc_gt_all_holdout=("auc_gt_all_holdout", "first"),
                                                     n=("dataset_size_n", "first")).groupby("method").mean()
            ms = [m for m in methods if m in per.index]
            for mi, m in enumerate(ms):
                for qi, (col, label, color) in enumerate(metrics):
                    ax.bar(mi + (qi - 1) * 0.27, per.loc[m, col], width=0.25, color=color,
                           label=label if mi == 0 else None)
                ax.text(mi, 0.03, f"N={per.loc[m, 'n']:.0f}", ha="center", fontsize=LEGEND_SIZE - 2)
            ax.axhline(THRESHOLD, color="red", ls="--", lw=1.5, alpha=0.7)
            ax.axhline(0.85, color="green", ls=":", lw=1.5, alpha=0.8)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([METHODS[m][0].replace(" (", "\n(") for m in ms], fontsize=TICK_SIZE - 2)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{REAL[ds]}, Pseudo-GT k = {k}", fontsize=TITLE_SIZE - 3, fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(axis="y", labelsize=TICK_SIZE)
            if j == 0:
                ax.set_ylabel("AUC (holdout, mean of 3 seeds)", fontsize=LABEL_SIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=LEGEND_SIZE, frameon=False)
    fig.suptitle("Part C: real-world hardening (Cost_1). Red dashed: 0.70 hardness; green dotted: 0.85 Pseudo-GT floor",
                 fontsize=TITLE_SIZE - 1, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- Phase 6.0.2 (proxy gap)


def _case_label(track: str, k: int | None, cost: str) -> str:
    return f"{GAP_NAMES[track]}{'' if k is None else f' k={k}'}, {COSTS[cost]}"


def _seed_strongest(df: pd.DataFrame, method: str, min_gt: float) -> pd.DataFrame:
    """Per-seed holdout metrics of one method mask with the strongest selector (stricter than the winner rule)."""
    d = df.loc[df["method"] == method]
    g = d.groupby("seed").agg(n=("dataset_size_n", "first"), auc_all=("auc_all_holdout", "first"),
                              fs=("auc_after_fs_holdout", "max"), gt=("auc_gt_all_holdout", "first"),
                              fs_test=("auc_after_fs", "max"), auc_all_test=("auc_all", "first"),
                              gt_test=("auc_gt_all", "first"))
    g["sel"] = d.loc[d.groupby("seed")["auc_after_fs_holdout"].idxmax()].set_index("seed")["fs_selector"]
    g["hard"] = (g["auc_all"] <= THRESHOLD) & (g["fs"] <= THRESHOLD) & (g["gt"] >= min_gt)
    g["hard_test"] = (g["auc_all_test"] <= THRESHOLD) & (g["fs_test"] <= THRESHOLD) & (g["gt_test"] >= min_gt)
    return g


def _gap_rows(res: dict) -> pd.DataFrame:
    """One row per proxy-gap case x STG variant: holdout seed means, Hard, control test, spec check."""
    rows = []
    for (track, k, cost, tag), s in res["G_sum"].items():
        method, short, label = VARIANTS[tag]
        min_gt = 0.90 if k is None else 0.85
        r = s.set_index("method").loc[method]
        t = res["G_tests"][(track, k, cost, tag)]
        th = t.loc[(t["optimizer"] == short) & (t["split"] == "holdout")].iloc[0]
        seeds = _seed_strongest(res["G"][(track, k, cost, tag)], method, min_gt)
        n_ok = r["dataset_size_n_mean"] >= 100
        rows.append({"track": track, "k": k, "cost": cost, "tag": tag, "label": label, "min_gt": min_gt,
                     "N": r["dataset_size_n_mean"], "N_std": r["dataset_size_n_std"],
                     "auc_all": r["auc_all_holdout_mean"], "fs": r["auc_after_fs_holdout_mean"],
                     "fs_sel": r["fs_selector_holdout"], "gt": r["auc_gt_all_holdout_mean"],
                     "fs_test": r["auc_after_fs_mean"], "hard_test": bool(r["hard"]), "hard_hold": bool(r["hard_holdout"]),
                     "hard_seeds": int(seeds["hard"].sum()), "n_seeds": len(seeds),
                     "ctrl": th["auc_ctrl"], "p_hold": th["fisher_p"], "per_seed_p": th["per_seed_p"],
                     "verdict": _verdict(t, short), "n_ok": bool(n_ok),
                     "spec": bool(r["hard_holdout"]) and (bool(n_ok) or cost == "legacy")})
    return pd.DataFrame(rows)


def _gap_table(rows: pd.DataFrame, cases: list) -> pd.DataFrame:
    out = []
    for track, k, cost in cases:
        for _, r in rows.loc[(rows["track"] == track) & (rows["k"].fillna(-1) == (-1 if k is None else k))
                             & (rows["cost"] == cost)].iterrows():
            out.append({"Case": _case_label(track, k, cost), "Variant": r["label"],
                        "N": _fmt(r["N"], r["N_std"], 0),
                        "AUC_all": f"{r['auc_all']:.3f}",
                        "AUC_AFTER_FS": f"{r['fs']:.3f} ({r['fs_sel']})",
                        "AUC_gt" if k is None else "AUC_PseudoGT": f"{r['gt']:.3f}",
                        "Hard test / holdout": f"{'Yes' if r['hard_test'] else 'No'} / {'Yes' if r['hard_hold'] else 'No'}",
                        "Hard seeds (strongest)": f"{r['hard_seeds']} / {r['n_seeds']}",
                        "Control": f"{r['ctrl']:.3f}",
                        "Fisher p": _fmt_p(r["p_hold"]),
                        "Verdict": r["verdict"],
                        "FS target": "n/a" if cost == "legacy" else
                        ("Yes" if r["fs"] <= THRESHOLD and r["gt"] >= r["min_gt"] and r["N"] >= 100 else "No")})
    df = pd.DataFrame(out)
    if "AUC_gt" in df and "AUC_PseudoGT" in df:
        df["AUC_gt"] = df["AUC_gt"].fillna(df.pop("AUC_PseudoGT"))
    return df


def _selector_table(res: dict) -> pd.DataFrame:
    """Holdout AUC_AFTER_FS per selector (seed means): where each STG variant leaks."""
    rows = []
    for track, k, cost in GAP_CASES:
        for tag, (method, _, label) in VARIANTS.items():
            df = res["G"].get((track, k, cost, tag))
            if df is None:
                continue
            per = df.loc[df["method"] == method].groupby("fs_selector")["auc_after_fs_holdout"].mean()
            rec = df.loc[df["method"] == method].groupby("fs_selector")["recall_fs"].mean()
            rows.append({"Case": _case_label(track, k, cost), "Variant": label,
                         **{f"{s} (holdout)": f"{per.get(s, np.nan):.3f}" for s in ("ANOVA", "ExtraTrees", "LinearSVC")},
                         "GT recall A / ET / L1 (test)": " / ".join(f"{rec.get(s, np.nan):.2f}" for s in ("ANOVA", "ExtraTrees", "LinearSVC"))})
    return pd.DataFrame(rows)


def _seed_table(res: dict) -> pd.DataFrame:
    rows = []
    for (track, k, cost, tag), df in res["G"].items():
        method, short, label = VARIANTS[tag]
        min_gt = 0.90 if k is None else 0.85
        seeds = _seed_strongest(df, method, min_gt)
        ps = res["G_tests"][(track, k, cost, tag)]
        ps = ps.loc[(ps["optimizer"] == short) & (ps["split"] == "holdout")].iloc[0]["per_seed_p"]
        for (seed, r), p in zip(seeds.iterrows(), ps):
            rows.append({"Case": _case_label(track, k, cost), "Variant": label, "Seed": seed, "N": int(r["n"]),
                         "AUC_all": f"{r['auc_all']:.3f}", "AUC_AFTER_FS (strongest)": f"{r['fs']:.3f} ({r['sel']})",
                         "AUC_gt": f"{r['gt']:.3f}", "Hard": "Yes" if r["hard"] else "No", "Empirical p": f"{p:.3f}"})
    return pd.DataFrame(rows)


def _gap_budget_table(diag: pd.DataFrame) -> pd.DataFrame:
    if diag.empty:
        return pd.DataFrame()
    g = diag.groupby(["track", "tag"]).agg(evals=("true_cost_evals", "mean"), rt=("runtime_s", "mean"),
                                           rt_sd=("runtime_s", "std")).reset_index()
    return pd.DataFrame({"Data": g["track"].map(GAP_NAMES), "Variant": g["tag"].map(lambda t: VARIANTS[t][2]),
                         "True-cost evaluations": g["evals"].round(0).astype(int),
                         "Runtime per seed (s)": [f"{a:.0f} ± {b:.0f}" for a, b in zip(g["rt"], g["rt_sd"].fillna(0))]})


def _plot_gap(res: dict, path: Path) -> None:
    """Holdout strongest-selector AUC_AFTER_FS of the three STG variants vs. their size-matched controls."""
    cases = [c for c in GAP_CASES if any((*c, t) in res["G"] for t in VARIANTS)]
    ncol = 4
    nrow = int(np.ceil((len(cases) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.8 * nrow), sharey=True, squeeze=False)
    flat = list(axes.ravel())
    colors = {"base": "tab:red", "mc": "tab:pink", "dp": "tab:brown"}
    for ax, (track, k, cost) in zip(flat, cases):
        base_line = None
        for i, tag in enumerate(VARIANTS):
            df = res["G"].get((track, k, cost, tag))
            if df is None:
                continue
            method, short, label = VARIANTS[tag]
            best = _strongest(df, "_holdout")
            o = best.loc[best["method"] == method].groupby("seed")["auc"].mean()
            c = best.loc[best["method"] == f"{short} Control"].groupby("seed")["auc"].mean()
            base_line = best.loc[best["method"] == "Baseline", "auc"].mean()
            n = df.loc[df["method"] == method].groupby("seed")["dataset_size_n"].first().mean()
            ax.bar(i - 0.2, o.mean(), 0.38, yerr=o.std(), color=colors[tag], capsize=3, label=label)
            ax.bar(i + 0.2, c.mean(), 0.38, yerr=c.std(), color=colors[tag], alpha=0.3, hatch="//",
                   edgecolor=colors[tag], capsize=3, label=f"{label} control")
            ax.text(i - 0.2, o.mean() + o.std() + 0.01, f"{o.mean():.2f}", ha="center", fontsize=LEGEND_SIZE - 3)
            ax.text(i, 0.04, f"N={n:.0f}", ha="center", fontsize=LEGEND_SIZE - 2)
        if base_line is not None:
            ax.axhline(base_line, color="tab:green", lw=2.5, label="Baseline (full pool)")
        ax.axhline(THRESHOLD, color="red", ls="--", lw=1.5, alpha=0.7, label="0.70 hardness threshold")
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(["STG\n(6.0.1)", "Multi-\nCheck", "Dual-\nProxy"], fontsize=TICK_SIZE - 1)
        ax.set_ylim(0, 1.08)
        ax.set_title(_case_label(track, k, cost).replace(", ", "\n"), fontsize=TITLE_SIZE - 4, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="y", labelsize=TICK_SIZE)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC_AFTER_FS, strongest\nselector (holdout)", fontsize=LABEL_SIZE - 1)
    handles, labels = flat[0].get_legend_handles_labels()
    for ax in flat[len(cases):]:
        ax.axis("off")
    flat[-1].legend(handles, labels, loc="center", fontsize=LEGEND_SIZE, frameon=False)
    fig.suptitle("Phase 6.0.2: closing the in-loop proxy gap (holdout split, mean ± std over 3 seeds)",
                 fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_dp_curve(hist: pd.DataFrame, path: Path) -> None:
    sur = hist.loc[hist["source"] == "surrogate"].sort_values("step")
    true = hist.loc[hist["source"] == "threshold"].sort_values("step")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    for col, label, color in (("s_auc_fs", "soft ANOVA branch", "tab:red"), ("s_auc_l1", "soft L1-LinearSVC branch", "tab:brown"),
                              ("s_auc_gt", "AUC_gt surrogate", "tab:green"), ("s_auc_all", "AUC_all surrogate", "tab:gray")):
        ax.plot(sur["step"], sur[col].rolling(5, min_periods=1).mean(), color=color, lw=3, ls="--", label=label)
    ax.plot(true["step"], true["true_auc_after_fs"], color="black", lw=0, marker="o", ms=8,
            label="true AUC_AFTER_FS (max of 3 selectors)")
    ax.plot(true["step"], true["true_auc_gt"], color="tab:green", lw=0, marker="o", ms=8, label="true AUC_gt")
    ax.axhline(THRESHOLD, color="red", ls=":", lw=1.5)
    ax.axhline(0.90, color="green", ls=":", lw=1.5)
    ax.set_xlabel("Gradient step", fontsize=LABEL_SIZE)
    ax.set_ylabel("AUC on the test split", fontsize=LABEL_SIZE)
    ax.legend(fontsize=LEGEND_SIZE - 1, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.set_title("Surrogate branches vs. true AUC", fontsize=TITLE_SIZE - 2, fontweight="bold")
    ax = axes[1]
    ax.plot(sur["step"], sur["expected_n"], color="tab:brown", lw=3, label="E[N] = sum of P(z_i > 0)")
    ax.plot(sur["step"], sur["mask_n"], color="black", lw=2, ls="--", label="mask N (mu_i > 0)")
    ax.axhline(50, color="gray", ls=":", lw=1.5, label="N = 50 floor")
    ax.set_xlabel("Gradient step", fontsize=LABEL_SIZE)
    ax.set_ylabel("Kept samples", fontsize=LABEL_SIZE)
    ax.legend(fontsize=LEGEND_SIZE)
    ax.set_title("Gate openness", fontsize=TITLE_SIZE - 2, fontweight="bold")
    for a in axes:
        a.grid(True, alpha=0.3)
        a.tick_params(labelsize=TICK_SIZE)
    fig.suptitle("STG-DualProxy training, Model 2 (Madelon), Cost_1, seed 42", fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- compute


def compute() -> dict:
    """Load every Phase 6 output, build all tables, print them to stdout."""
    res: dict = {"A": {}, "A_sum": {}, "A_tests": {}, "C": {}, "C_sum": {}, "C_tests": {},
                 "CL": {}, "CL_sum": {}, "CL_tests": {}}
    for track in TRACKS:
        for cost in COSTS:
            df = _load_seeds(f"{track}_{cost}")
            if df is None:
                continue
            res["A"][(track, cost)] = df
            res["A_sum"][(track, cost)] = _summarize(df, 0.90)
            res["A_tests"][(track, cost)] = _tests(df)
    res["repro"] = _repro_check(res["A"])
    for ds in REAL:
        for k in (10, 20):
            for cost, tag in (("v1", "C"), ("legacy", "CL")):
                df = _load_seeds(f"{ds}_k{k}_{cost}")
                if df is None:
                    continue
                res[tag][(ds, k)] = df
                res[f"{tag}_sum"][(ds, k)] = _summarize(df, 0.85)
                res[f"{tag}_tests"][(ds, k)] = _tests(df)
            if (ds, k) in res["C"]:
                res.setdefault("C_cfg", {})[(ds, k)] = _load_config(f"{ds}_k{k}_v1")

    cost_rows = []
    for (track, cost), df in res["A"].items():
        for m in ("Simulated Annealing", "Genetic Algorithm", "Sample STG"):
            info = _n_and_hard(df, m, 0.90)
            if info:
                cost_rows.append({"track": track, "cost": cost, "method": m, **info,
                                  "verdict": _verdict(res["A_tests"][(track, cost)], SHORT[m])})
    res["cost_rows"] = pd.DataFrame(cost_rows)

    # Budget / runtime from the optimizer diagnostics.
    diag = []
    for (track, cost) in res["A"]:
        d = _load_seeds(f"{track}_{cost}", "phase_6_0_0_optimizer_diagnostics.csv")
        d = d.loc[d["method"].isin(["Simulated Annealing", "Genetic Algorithm", "Sample STG"])]
        diag.append(d.assign(track=track, cost=cost))
    res["diag"] = pd.concat(diag) if diag else pd.DataFrame()

    # Lambda calibration.
    cal = []
    for f in sorted((PHASE / "calibration").glob("*_lambda*/*/" + RESULTS)):
        lam = float(f.parts[-3].split("lambda")[1])
        d = pd.read_csv(f)
        cal.append(d.assign(lam=lam))
    res["calib"] = pd.concat(cal) if cal else None

    # STG training history (Madelon, Cost_1, seed 42).
    h = _load_seeds("model2_v1", "phase_6_0_0_stg_history.csv")
    res["stg_hist"] = None if h is None else h.loc[h["seed"] == 42]

    # Phase 6.0.2: proxy-gap runs (STG-MultiCheck and STG-DualProxy), next to the 6.0.1 STG frames.
    res["G"], res["G_sum"], res["G_tests"], gdiag = {}, {}, {}, []
    for track, k, cost in GAP_CASES:
        min_gt = 0.90 if k is None else 0.85
        stem = track if k is None else f"{track}_k{k}"
        base = res["A"].get((track, cost)) if k is None else res["C" if cost == "v1" else "CL"].get((track, k))
        for tag in VARIANTS:
            df = base if tag == "base" else _load_seeds(f"{stem}_{cost}_{tag}")
            if df is None:
                continue
            key = (track, k, cost, tag)
            res["G"][key] = df
            res["G_sum"][key] = _summarize(df, min_gt)
            res["G_tests"][key] = _tests(df)
            d = _load_seeds(f"{stem}_{cost}" + ("" if tag == "base" else f"_{tag}"), "phase_6_0_0_optimizer_diagnostics.csv")
            if d is not None:
                d = d.loc[d["method"] == VARIANTS[tag][0]]
                gdiag.append(d.assign(track=track, k=k, cost=cost, tag=tag))
    res["G_diag"] = pd.concat(gdiag) if gdiag else pd.DataFrame()
    h = _load_seeds("model2_v1_dp", "phase_6_0_0_stg_history.csv")
    res["dp_hist"] = None if h is None else h.loc[h["seed"] == 42]

    # Part B.
    for grid in ("core", "secondary"):
        f = PHASE / "madelon_grid" / grid / f"madelon_grid_{grid}.csv"
        if f.exists():
            cells = _grid_cells(pd.read_csv(f))
            res[f"grid_{grid}_cells"] = cells
            res[f"grid_{grid}"] = _grid_cell_means(cells)
    return res


def _repro_check(frames: dict) -> pd.DataFrame:
    """Legacy-cost SA / GA / Peeling of Phase 6.0.1 vs. the Report 5 runs (same evaluator, seeds and RNGs)."""
    rows = []
    for track in TRACKS:
        if (track, "legacy") not in frames:
            continue
        new = frames[(track, "legacy")]
        old = _load_phase5(track)
        for m in ("Baseline", "Random Peeling", "Simulated Annealing", "Genetic Algorithm"):
            cols = ["seed", "fs_selector", "dataset_size_n", "auc_all_holdout", "auc_after_fs_holdout"]
            a = new.loc[new["method"] == m, cols].set_index(["seed", "fs_selector"]).sort_index()
            b = old.loc[old["method"] == m, cols].set_index(["seed", "fs_selector"]).sort_index()
            if a.empty or b.empty:
                continue
            rows.append({"track": track, "method": m, "max_abs_diff_n": float((a["dataset_size_n"] - b["dataset_size_n"]).abs().max()),
                         "max_abs_diff_auc": float((a[cols[3:]] - b[cols[3:]]).abs().max().max())})
    return pd.DataFrame(rows)


def _cross_cost_table(res: dict, tag: str = "A") -> pd.DataFrame:
    """One row per (track, method, cost): kept N, holdout AUCs (seed means), Hard and the control verdict."""
    rows = []
    sums, tests = res[f"{tag}_sum"], res[f"{tag}_tests"]
    keys = sorted({k[0] for k in sums}, key=list(TRACKS).index) if tag == "A" else None
    for track in keys:
        for m in ("Random Peeling", "Simulated Annealing", "Genetic Algorithm", "Sample STG"):
            for cost in COSTS:
                if (track, cost) not in sums:
                    continue
                s = sums[(track, cost)].set_index("method")
                if m not in s.index:
                    continue
                r = s.loc[m]
                short = {"Random Peeling": "Peeling", **SHORT}[m]
                rows.append({"Track": TRACKS[track], "Method": METHODS[m][0], "Cost": COSTS[cost],
                             "N": _fmt(r["dataset_size_n_mean"], r["dataset_size_n_std"], 0),
                             "AUC_all": f"{r['auc_all_holdout_mean']:.3f}",
                             "AUC_AFTER_FS": f"{r['auc_after_fs_holdout_mean']:.3f} ({r['fs_selector_holdout']})",
                             "AUC_gt": f"{r['auc_gt_all_holdout_mean']:.3f}",
                             "Hard test / holdout": f"{'Yes' if r['hard'] else 'No'} / {'Yes' if r['hard_holdout'] else 'No'}",
                             "Verdict": _verdict(tests[(track, cost)], short)})
    return pd.DataFrame(rows)


def _real_cost_table(res: dict) -> pd.DataFrame:
    """Real data: Cost_1 vs. legacy cost per dataset, k and optimizer (holdout seed means)."""
    rows = []
    for key in sorted(set(res["C_sum"]) & set(res["CL_sum"])):
        for m in ("Simulated Annealing", "Genetic Algorithm", "Sample STG"):
            for cost, tag in (("legacy", "CL"), ("v1", "C")):
                r = res[f"{tag}_sum"][key].set_index("method").loc[m]
                rows.append({"Dataset": REAL[key[0]], "k": key[1], "Method": METHODS[m][0], "Cost": COSTS[cost],
                             "N": _fmt(r["dataset_size_n_mean"], r["dataset_size_n_std"], 0),
                             "AUC_all": f"{r['auc_all_holdout_mean']:.3f}",
                             "AUC_AFTER_FS": f"{r['auc_after_fs_holdout_mean']:.3f}",
                             "AUC_PseudoGT": f"{r['auc_gt_all_holdout_mean']:.3f}",
                             "Hard (holdout)": "Yes" if r["hard_holdout"] else "No",
                             "Verdict": _verdict(res[f"{tag}_tests"][key], SHORT[m])})
    return pd.DataFrame(rows)


def _print_tables(res: dict) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for (track, cost), s in res["A_sum"].items():
        print(f"\n=== Part A: {TRACKS[track]} / {COSTS[cost]} ===")
        print(_method_table(s).to_string(index=False))
    blocks = [(TRACKS[t], COSTS[c], res["A_tests"][(t, c)]) for (t, c) in res["A_tests"]]
    print("\n=== Part A: method vs. size-matched control ===")
    print(_test_table(blocks).to_string(index=False))
    for (ds, k), s in res["C_sum"].items():
        print(f"\n=== Part C: {REAL[ds]} k={k} ===")
        print(_method_table(s, "AUC_PseudoGT").to_string(index=False))
    if res["C_tests"]:
        print("\n=== Part C: method vs. size-matched control ===")
        print(_test_table([(REAL[d], f"k={k}", t) for (d, k), t in res["C_tests"].items()]).to_string(index=False))
    print("\n=== 6.0.1: legacy arm vs. Report 5 (reproduction check) ===")
    print(res["repro"].to_string(index=False))
    print("\n=== 6.0.1: cross-cost comparison (holdout) ===")
    print(_cross_cost_table(res).to_string(index=False))
    if res["CL_sum"]:
        print("\n=== 6.0.1: real data, legacy vs. Cost_1 (holdout) ===")
        print(_real_cost_table(res).to_string(index=False))
        print(_test_table([(REAL[d], f"k={k} legacy", t) for (d, k), t in res["CL_tests"].items()]).to_string(index=False))
    if res["G"]:
        print("\n=== 6.0.2: proxy gap (holdout) ===")
        print(_gap_table(_gap_rows(res), GAP_CASES).to_string(index=False))
        print(_selector_table(res).to_string(index=False))
        print(_seed_table(res).to_string(index=False))
        print(_gap_budget_table(res["G_diag"]).to_string(index=False))
    if "grid_core" in res:
        print("\n=== Part B core grid (mean over seeds) ===")
        print(res["grid_core"][["class_sep", "n_informative", "auc_all", "fs", "auc_gt", "best_fs_h", "any_hard_t",
                                "any_hard_h", "stg_n", "ga_n", "regime"]].round(3).to_string(index=False))
    if "grid_secondary" in res:
        print("\n=== Part B secondary sweeps ===")
        g = res["grid_secondary"]
        print(g[GRID_KEYS[:1] + ["class_sep"] + GRID_KEYS[2:] + ["fs", "auc_gt", "best_fs_h", "any_hard_t",
                                                                 "any_hard_h", "regime"]].round(3).to_string(index=False))


# ----------------------------------------------------------------------------- static text

METHOD_TEXT = r"""## 2. Mathematical Framework and Algorithms

### 2.1 Cost functions without the sample-size bias

All Phase 6 searches minimize a member of one cost family (`build_cost_evaluator` in `src/sample_gating.py`). The four penalty terms are the Report 4 terms and stay unchanged. For a sample mask $w \in \{0, 1\}^{N_{\mathrm{pool}}}$ with $\text{selected\_N} = \sum_i w_i$:

$$\text{hardness\_penalty} = 1000 \cdot \max\left(0,\; \max(\mathrm{AUC}_{\mathrm{all}}, \mathrm{AUC}_{\mathrm{AFTER\_FS}}) - 0.70\right)$$

$$\text{gt\_penalty} = 1000 \cdot \max\left(0,\; 0.90 - \mathrm{AUC}_{\mathrm{gt}}\right), \quad \text{size\_penalty} = 1000 \cdot \max\left(0,\; 50 - \text{selected\_N}\right)$$

$$\text{balance\_penalty} = 1000 \cdot \max\left(0,\; 0.40 - \text{minority\_ratio}\right)$$

$$\mathrm{Cost}_1(w) = \text{hardness\_penalty} + \text{gt\_penalty} + \text{size\_penalty} + \text{balance\_penalty}$$

$$\mathrm{Cost}_2(w) = -\lambda_{\mathrm{size}} \cdot \text{selected\_N} + \mathrm{Cost}_1(w), \quad \lambda_{\mathrm{size}} = 0.5$$

$$\mathrm{Cost}_{\mathrm{legacy}}(w) = +\text{selected\_N} + \mathrm{Cost}_1(w)$$

The legacy cost is the Report 4 / 5 cost (`build_subset_evaluator`, unchanged), so every removed sample lowered the cost by 1. In Phase 6.0.1 it is a third arm of the same benchmark: all methods, Sample STG included, run under all three costs. For STG the legacy cost is the size weight $\lambda_{\mathrm{size}} = -1$ in the loss below, so the gates are pushed to close. Under $\mathrm{Cost}_1$ all feasible masks have cost 0, so the search has no reason to remove more samples once the constraints hold. Under $\mathrm{Cost}_2$ every kept sample is worth 0.5. This is small next to the penalties: one AUC point above the threshold (0.01) costs 10, the same as 20 samples. For Part C the oracle floor is 0.85 (Pseudo-GT) instead of 0.90.

**Calibration.** For $\lambda_{\mathrm{size}}$ we ran GA (30 x 20) and STG with $\lambda_{\mathrm{size}} \in \{0.1, 0.25, 0.5\}$ on seed 41, which is not an evaluation seed (Appendix A). The kept N grows with $\lambda_{\mathrm{size}}$, and the in-loop feasibility at 0.5 is not lower than at 0.1. We therefore use the largest value of the range, 0.5.

### 2.2 Continuous Sample STG

**Idea.** We relax the binary mask with one stochastic gate per training sample. This is the construction of the Probabilistic Robust AutoEncoder (Lindenbaum, Aizenbud and Kluger, Eq. 2), which uses STG gates (Yamada et al., 2020) to drop outlier samples from an autoencoder loss. Here the gates drop samples from the training set of a classifier:

$$z_i = \max\left(0,\; \min\left(1,\; \mu_i + \epsilon_i\right)\right), \quad \epsilon_i \sim N(0, \sigma^{2}), \quad \sigma = 0.5$$

The expected number of open gates is differentiable in closed form ($\Phi$ is the standard normal CDF):

$$\mathrm{E}\left[\| z \|_0\right] = \sum_{i} P(z_i > 0) = \sum_{i} \Phi(\mu_i / \sigma)$$

**The problem: the true cost has no gradient.** $\mathrm{AUC}_{\mathrm{all}}$, $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ and $\mathrm{AUC}_{\mathrm{gt}}$ come from ExtraTrees trained on the selected samples. Tree training is not differentiable in the sample weights, and AUC is a step function. We therefore train the gates on a differentiable **surrogate of the same cost**, and we use the true cost only to choose the final mask.

**Surrogate classifier.** A sample-weighted kernel ridge classifier has a closed-form solution, so its test scores are a smooth function of $z$:

$$c(z) = \left(Z K + a I\right)^{-1} Z y, \quad f(x) = k(x)^{T} c(z), \quad Z = \mathrm{diag}(z), \; y_i \in \{-1, +1\}$$

A gate $z_i = 0$ removes sample $i$ exactly ($c_i = 0$), so the surrogate moves continuously between real sub-samples. We use three kernels, one for each AUC in the cost: a linear kernel on all P features ($\mathrm{sAUC}_{\mathrm{all}}$), an RBF kernel on the GT columns ($\mathrm{sAUC}_{\mathrm{gt}}$), and an RBF kernel on a *soft top-k ANOVA selection* ($\mathrm{sAUC}_{\mathrm{FS}}$). The soft selection gives feature $j$ the weight

$$a_j(z) = \mathrm{sigmoid}\left(\frac{F_j(z) - F_{(k)}}{t_F}\right), \quad F_j(z) = \frac{\left(m_{1j}(z) - m_{0j}(z)\right)^{2}}{v_j(z)}$$

where $m_{1j}, m_{0j}, v_j$ are the $z$-weighted class means and pooled variance of feature $j$, and $F_{(k)}$ is the k-th largest score. The gradient therefore also flows through *which* features the FS step picks. The AUC on the test split is replaced by its pairwise-sigmoid relaxation, with standardized scores $s$ and $t = 0.25$:

$$\mathrm{sAUC} = \frac{1}{n_{+} n_{-}} \sum_{p, n} \mathrm{sigmoid}\left(\frac{s_p - s_n}{t}\right)$$

**Loss.** The loss copies the hinge structure of the cost, with small safety margins because the surrogate and the trees do not agree exactly:

$$L(\mu) = \mathrm{E}_{\epsilon}\left[1000 \cdot \max(0, \max(\mathrm{sAUC}_{\mathrm{all}}, \mathrm{sAUC}_{\mathrm{FS}}) - 0.65) + 1000 \cdot \max(0, 0.93 - \mathrm{sAUC}_{\mathrm{gt}}) + 1000 \cdot \max(0, 0.42 - \mathrm{minority}(z))\right] + 1000 \cdot \max(0, 55 - \mathrm{E}[N]) - \lambda_{\mathrm{size}} \mathrm{E}[N]$$

**Gradient flow.** With the reparameterization $z_i = \mathrm{clip}(\mu_i + \epsilon_i)$, the chain rule gives

$$\frac{\partial L}{\partial \mu_i} = \mathrm{E}_{\epsilon}\left[\frac{\partial L}{\partial z_i} \cdot 1\{0 < \mu_i + \epsilon_i < 1\}\right] + \left(1000 \cdot 1\{\mathrm{E}[N] < 55\} - \lambda_{\mathrm{size}}\right) \frac{\phi(\mu_i / \sigma)}{\sigma}$$

where $\partial L / \partial z_i$ goes through the linear solve for $c(z)$ and through $a_j(z)$. We use 2 Monte Carlo draws per step, Adam (learning rate 0.05), 300 steps, $\mu_i(0) = 0.5$ (all gates open) and $\mu_i \in [-3, 3]$ (the bound of the PRAE analysis). Under $\mathrm{Cost}_1$ the loss is exactly 0 once the surrogate constraints hold, so the gates stop moving. This is the size-neutral behaviour we want.

**Mask extraction with the true cost.** Every 10 steps we threshold the gates ($w_i = 1\{\mu_i > 0\}$, that is $P(z_i > 0) > 0.5$) and score the mask with the true ExtraTrees cost. At the end we also score 12 class-balanced masks "keep the top m samples by $\mu$" for m from 50 to $N_{\mathrm{pool}}$. Here $\mu$ acts as a per-sample keep score, as in the inductive mode of PRAE. STG returns the mask with the lowest true cost. In total STG uses about 43 true-cost evaluations, against 1000 for SA and 2050 for GA.

**Our opinion of the proposal.** The idea works, with one change: the gates cannot be trained on the true cost, because the ExtraTrees AUC gives no gradient. A score-function (REINFORCE) estimator on the true cost is possible, but it is very noisy with 200 to 400 gates. The surrogate route is cheap and stable, and the true-cost check at each threshold keeps the result honest: the reported numbers never come from the surrogate. The main risk is a surrogate gap (kernel ridge is not ExtraTrees, and soft ANOVA is not LinearSVC). Section 3.5 measures this gap.

### 2.3 Benchmark protocol

- **Data.** Model 1 (spiked covariance, P = 5000, |GT| = 5, local SNR = 3.0; 200 / 200 / 200 pool / test / holdout), Model 2 (Madelon, P = 2000, |GT| = 10, class_sep = 1.3, 2 clusters per class; 250 / 250 / 250) and, new in 6.0.1, Model 3 (sparse linear: $X_{ij} \sim N(0, 1)$ iid, $\beta^*_j \sim U\{-1, +1\}$ on 5 of P = 5000 features, SNR = 3.0, median split of $y^* = X\beta^* + \varepsilon$; 200 / 200 / 200). These are the Report 5 configurations. Each seed (42, 43, 44) regenerates the dataset, with the same splits as Report 5.
- **Methods.** Baseline (full pool), Random Peeling ($\tau = 50$), SA (1000 iterations), GA (50 x 40), and Sample STG. For each method mask, 20 size-matched random controls draw the same number of samples per class at random.
- **Evaluation.** Every mask is scored with the full evaluation: ExtraTrees $\mathrm{AUC}_{\mathrm{all}}$ (depth 3), oracle $\mathrm{AUC}_{\mathrm{gt}}$, and $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ for three selectors (ANOVA, ExtraTrees, LinearSVC-L1) with k = |GT|. The search sees only the test split. The holdout split is never seen.
- **Tables.** The FS column shows the selector with the highest seed-averaged $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ (Report 4 rule). **Hard** means seed-mean $\mathrm{AUC}_{\mathrm{all}} \le 0.70$, $\mathrm{AUC}_{\mathrm{AFTER\_FS}} \le 0.70$ and $\mathrm{AUC}_{\mathrm{gt}} \ge 0.90$.
- **Control test (Report 5).** The statistic is the strongest-selector $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$. The per-seed p-value is $p = (1 + \#\{r : \mathrm{AUC}^{\mathrm{ctrl}}_r \le \mathrm{AUC}^{\mathrm{opt}}\}) / 21$, and the 3 seeds are combined with Fisher's method. **Verdict:** *adversarial* = significant on the holdout split ($p < 0.05$); *test-only* = significant only on the test split; *size* = not different from random masks of the same size.

### 2.4 STG-DualProxy: a multi-selector in-loop proxy (Phase 6.0.2)

Section 3.5 shows that the size-neutral masks fool ANOVA but not LinearSVC or ExtraTrees importance. Phase 6.0.2 changes Sample STG in two places, both inside the search loop. The reporting protocol (Section 2.3) is unchanged.

**(1) A soft L1-LinearSVC branch in the surrogate.** The reporting LinearSVC selector (`build_fs_candidates`, liblinear, $C = 1$) solves an L1-penalized squared-hinge problem. With sample weights $z$ (liblinear multiplies $C$ by the sample weight) it reads

$$\beta(z) = \arg\min_{\beta} \|\beta\|_1 + C \sum_{i} z_i \max\left(0,\; 1 - y_i x_i^{T} \beta\right)^{2}$$

where $x_i$ are the raw features plus an intercept column, as in the reporting selector. We solve it with FISTA, a proximal gradient method with the soft-thresholding operator $S_\tau$:

$$\beta^{t+1} = S_{1/L}\left(v^{t} - \frac{1}{L} \nabla f(v^{t})\right), \quad S_{\tau}(u) = \mathrm{sign}(u) \max(0, |u| - \tau), \quad L = 2 C \|X\|_2^{2}$$

Every step is differentiable in $z$ (almost everywhere), so the L1 support itself has a gradient. The solution is warm-started: 2000 iterations at the start, then, per gradient step and Monte Carlo draw, 40 iterations without gradient from the previous solution and 10 unrolled iterations with gradient (truncated backpropagation). From a cold start, the top-10 features of our solver agree with sklearn's LinearSVC in 9 or 10 of 10 on Madelon, PCMAC and BASEHOCK, so the branch models the actual reporting selector. The soft selection $b_j(z) = \mathrm{sigmoid}((|\beta_j(z)| - |\beta|_{(k)}) / t_\beta)$ feeds a third kernel ridge classifier with the same RBF kernel as the ANOVA branch, which gives $\mathrm{sAUC}_{\mathrm{L1}}$. The hardness term of the loss becomes

$$1000 \cdot \max\left(0,\; \max(\mathrm{sAUC}_{\mathrm{all}}, \mathrm{sAUC}_{\mathrm{FS}}, \mathrm{sAUC}_{\mathrm{L1}}) - 0.65\right)$$

**(2) A multi-selector true-cost check.** The masks that STG proposes (every 10 steps and in the final rank sweep) are scored with $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ = maximum over ANOVA, ExtraTrees importance and L1-LinearSVC on the test split. These are the reporting selectors, so a mask that is in-loop feasible is Hard on test with the strongest selector by construction. **For these variants the test split is no longer an independent check; only the holdout split is.** The legacy cost keeps its $+\text{selected\_N}$ term (`build_cost_evaluator` with size weight -1 and the multi-selector check; `build_subset_evaluator` is unchanged).

**Variants.** *STG-DualProxy* = (1) + (2). *STG-MultiCheck* = (2) only, with the original soft-ANOVA surrogate. This ablation separates the effect of a better gradient from the effect of a stricter mask choice. The extra cost is small: about 43 true-cost evaluations, each with three selector fits instead of one.
"""


# ----------------------------------------------------------------------------- markdown


def _r(res: dict, key: tuple, method: str) -> pd.Series:
    return res["A_sum" if key[0] in TRACKS else "C_sum"][key].set_index("method").loc[method]


def _t(res: dict, key: tuple, short: str, split: str = "holdout") -> pd.Series:
    t = res["A_tests" if key[0] in TRACKS else "C_tests"][key]
    return t.loc[(t["optimizer"] == short) & (t["split"] == split)].iloc[0]


def _share(x: float) -> str:
    return "n/a" if pd.isna(x) or x < 0 or x > 1.5 else f"{x:.0%}"


def _test_table_fmt(blocks) -> pd.DataFrame:
    tab = _test_table(blocks)
    tab["Selection share (holdout)"] = [
        s if d.startswith("-") else "none" for s, d in zip(tab["Selection share (holdout)"], tab["Delta (holdout)"])]
    return tab


def _budget_table(diag: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (track, cost, method), g in diag.groupby(["track", "cost", "method"]):
        rows.append({"Track": TRACKS[track], "Cost": COSTS[cost], "Method": METHODS[method][0],
                     "True-cost evaluations": f"{g['true_cost_evals'].mean():.0f}",
                     "Runtime per seed (s)": f"{g['runtime_s'].mean():.0f}",
                     "In-loop feasible seeds": f"{int(g['hardness_penalty'].eq(0).mul(g['gt_penalty'].eq(0)).mul(g['size_penalty'].eq(0)).mul(g['balance_penalty'].eq(0)).sum())} / {len(g)}"})
    order = {m: i for i, m in enumerate(["SA", "GA", "Sample STG (new)"])}
    out = pd.DataFrame(rows)
    return out.sort_values(["Track", "Cost", "Method"], key=lambda s: s.map(order) if s.name == "Method" else s)


def _calib_table(cal: pd.DataFrame) -> pd.DataFrame:
    cal = cal.loc[cal["method"] != "Baseline"]
    g = cal.groupby(["track", "lam", "method"]).agg(N=("dataset_size_n", "first"), feas=("optimizer_feasible", "first"),
                                                    fs=("auc_after_fs", "max"), fs_h=("auc_after_fs_holdout", "max"),
                                                    gt=("auc_gt_all", "first")).reset_index()
    return pd.DataFrame({"Track": g["track"].map(TRACKS), "lambda_size": g["lam"], "Method": g["method"].map(lambda m: METHODS[m][0]),
                         "N": g["N"].astype(int), "In-loop feasible": g["feas"].map({True: "Yes", False: "No"}),
                         "AUC_AFTER_FS strongest (test / holdout)": [f"{a:.3f} / {b:.3f}" for a, b in zip(g["fs"], g["fs_h"])],
                         "AUC_gt (test)": g["gt"].round(3)})


def _grid_core_table(core: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ninf in sorted(core["n_informative"].unique()):
        row = {"n_informative": ninf}
        for sep in sorted(core["class_sep"].unique()):
            r = core.loc[(core["n_informative"] == ninf) & (core["class_sep"] == sep)].iloc[0]
            row[f"sep {sep:.1f}"] = f"{r['regime']} ({r['any_hard_t']:.0%} / {r['any_hard_h']:.0%})"
        rows.append(row)
    return pd.DataFrame(rows)


def _grid_secondary_table(sec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in ("n_redundant", "n_clusters_per_class", "flip_y", "n_features", "n_pool"):
        s = sec.loc[sec["factor"] == f]
        for level in sorted(s[f].unique()):
            row = {"Factor": f, "Level": level}
            for sep in sorted(s["class_sep"].unique()):
                r = s.loc[(s[f] == level) & (s["class_sep"] == sep)].iloc[0]
                row[f"sep {sep}: base FS / gt"] = f"{r['fs']:.2f} / {r['auc_gt']:.2f}"
                row[f"sep {sep}: success test / holdout"] = f"{r['regime']} {r['any_hard_t']:.0%} / {r['any_hard_h']:.0%}"
            rows.append(row)
    return pd.DataFrame(rows)


def _real_table(res: dict) -> pd.DataFrame:
    rows = []
    for (ds, k), s in sorted(res["C_sum"].items()):
        s = s.set_index("method")
        for m in ("Baseline", "Random Peeling", "Simulated Annealing", "Genetic Algorithm", "Sample STG"):
            if m not in s.index:
                continue
            r = s.loc[m]
            rows.append({"Dataset": REAL[ds], "k": k, "Method": METHODS[m][0],
                         "N": _fmt(r["dataset_size_n_mean"], r["dataset_size_n_std"], 0),
                         "AUC_all": _fmt(r["auc_all_holdout_mean"], r["auc_all_holdout_std"]),
                         "AUC_PseudoGT": _fmt(r["auc_gt_all_holdout_mean"], r["auc_gt_all_holdout_std"]),
                         "AUC_AFTER_FS": f"{_fmt(r['auc_after_fs_holdout_mean'], r['auc_after_fs_holdout_std'])} ({r['fs_selector_holdout']})",
                         "Recall of Pseudo-GT": _fmt(r["recall_fs_holdout_mean"], r["recall_fs_holdout_std"], 2),
                         "Hard (holdout)": "Yes" if r["hard_holdout"] else "No"})
    return pd.DataFrame(rows)


def _pgt_table(res: dict) -> pd.DataFrame:
    rows = []
    for (ds, k), cfg in sorted(res.get("C_cfg", {}).items()):
        p = cfg["pseudo_gt"]
        base = res["C_sum"][(ds, k)].set_index("method").loc["Baseline"]
        rows.append({"Dataset": REAL[ds], "k": k, "Chosen selector": p["selector"],
                     "5-fold CV AUC (ET / L1-SVC / MI)": " / ".join(f"{p['cv_auc'][n]:.3f}" for n in ("ExtraTrees", "LinearSVC-L1", "MutualInfo")),
                     "Baseline AUC_PseudoGT (holdout)": f"{base['auc_gt_all_holdout_mean']:.3f}",
                     "Oracle >= 0.85": "Yes" if base["auc_gt_all_holdout_mean"] >= 0.85 else "No",
                     "Baseline AUC_all (holdout)": f"{base['auc_all_holdout_mean']:.3f}"})
    return pd.DataFrame(rows)


def _rl(res: dict, key: tuple, method: str) -> pd.Series:
    return res["CL_sum"][key].set_index("method").loc[method]


def _count_verdicts(res: dict, tag: str, cost: str | None, short: str, verdict: str = "adversarial") -> tuple[int, int]:
    tests = {k: t for k, t in res[f"{tag}_tests"].items() if cost is None or k[1] == cost}
    return sum(_verdict(t, short) == verdict for t in tests.values()), len(tests)


GAP_NEW_BULLET = ("- **STG-DualProxy (new in 6.0.2).** Sample STG with a differentiable L1-LinearSVC selector (unrolled, "
                  "warm-started FISTA on the z-weighted L1 squared-hinge problem) next to the soft ANOVA selector in the gate "
                  "loss, and a true-cost mask check that takes the maximum over all three reporting selectors (Section 2.4). "
                  "Tested on Madelon (three costs) and PCMAC / BASEHOCK (k = 10, 20; Cost_1 and legacy), with an ablation "
                  "(STG-MultiCheck: stricter check only) and 20 size-matched controls per seed (Section 6).")


def _gap_section(res: dict, w, rel, plots: Path, n: int) -> int:
    rows = _gap_rows(res)
    w("## 6. Closing the In-Loop Proxy Gap (Phase 6.0.2)")
    w("")
    w("**Question.** Section 3.5 (and Section 5.2 for real data) shows that the size-neutral STG masks fool the in-loop ANOVA check, while LinearSVC and ExtraTrees importance still recover the signal on data the search never saw. Does a multi-selector in-loop proxy (Section 2.4) give holdout $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}} \\le 0.70$ under $\\mathrm{Cost}_1$ / $\\mathrm{Cost}_2$ with a large dataset ($N \\ge 100$), while the oracle stays strong ($\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.90$, or $\\mathrm{AUC}_{\\mathrm{Pseudo\\_GT}} \\ge 0.85$)?")
    w("")
    w("**Setup.** Same data, splits, seeds (42, 43, 44), constraints and STG hyper-parameters as Sections 3 and 5 (300 steps, $\\sigma = 0.5$, learning rate 0.05; $\\lambda_{\\mathrm{size}} = 0.5$ for $\\mathrm{Cost}_2$). Cases: Model 2 (Madelon) under $\\mathrm{Cost}_1$, $\\mathrm{Cost}_2$ and the legacy cost; PCMAC and BASEHOCK with a Pseudo-GT of k = 10 and 20 under $\\mathrm{Cost}_1$ and the legacy cost. Each case has three variants: **STG (6.0.1)** (the runs of Sections 3 and 5, reused), **STG-MultiCheck** (ablation) and **STG-DualProxy**. Each variant mask has 20 size-matched random controls per seed, and the evaluation is the full 3-selector evaluation on test and holdout. The new runs contain only STG, so their controls are the first draws of the seed + 1000 random stream, while the 6.0.1 STG controls were drawn after the Peeling, SA and GA controls. The control distributions are the same, but the draws are not.")
    w("")
    w("### 6.1 Results on the holdout split")
    w("")
    w(f"**Table {n}. Madelon: the three STG variants on the holdout split (seed means; FS column: seed-averaged winner selector, as in Section 3; Hard seeds: seeds where all three conditions hold with the strongest selector). Control: mean strongest-selector AUC_AFTER_FS of the 20 size-matched random masks; Fisher p combines the 3 per-seed p-values (minimum 0.006). FS target: AUC_AFTER_FS <= 0.70, oracle floor and N >= 100 (the Phase 6.0.2 criterion; not applicable to the legacy cost, whose N is 50).**")
    w("")
    w(_md_table(_gap_table(rows, [c for c in GAP_CASES if c[0] == "model2"])))
    w("")
    n += 1
    w(f"**Table {n}. PCMAC and BASEHOCK: the three STG variants on the holdout split (same columns; oracle floor AUC_PseudoGT >= 0.85).**")
    w("")
    w(_md_table(_gap_table(rows, [c for c in GAP_CASES if c[0] != "model2"])))
    w("")
    n += 1
    w(f"![Figure 7. Phase 6.0.2 on the unseen holdout split. Per case: strongest-selector AUC_AFTER_FS of the three STG variants (solid) and of their 20 size-matched random controls (hatched). Green: Baseline; red dashed: 0.70; N: kept samples.]({rel(plots / 'proxy_gap_holdout.png')})")
    w("")
    for line in _gap_text_results(res, rows):
        w(line)
        w("")
    w("### 6.2 Where the masks leak")
    w("")
    w(f"**Table {n}. Holdout AUC_AFTER_FS per selector (seed means) and recall of the (Pseudo-)GT per selector on the test split.**")
    w("")
    w(_md_table(_selector_table(res)))
    w("")
    n += 1
    for line in _gap_text_selectors(res, rows):
        w(line)
        w("")
    if res["dp_hist"] is not None:
        w("### 6.3 How STG-DualProxy trains")
        w("")
        w(f"![Figure 8. STG-DualProxy on Madelon (Cost_1, seed 42). Left: the soft ANOVA and soft L1-LinearSVC branches of the surrogate (dashed) and the true 3-selector AUC_AFTER_FS of the thresholded mask (black dots). Right: expected and actual number of open gates.]({rel(plots / 'dualproxy_training_curve.png')})")
        w("")
        w(_gap_text_curve(res))
        w("")
    w("### 6.4 The remaining gap: from the search split to holdout")
    w("")
    w(f"**Table {n}. Strongest-selector AUC_AFTER_FS and AUC_all on the test split (seen by the search) and on holdout (never seen), seed means; Hard seeds with the strongest selector.**")
    w("")
    w(_md_table(_shift_table(res)))
    w("")
    n += 1
    w(_gap_text_shift(res))
    w("")
    w("### 6.5 Cost of the stricter proxy")
    w("")
    w(f"**Table {n}. True-cost evaluations and STG runtime per seed (mean ± std over the cases of a dataset). The 6.0.2 runs shared the machine with 65 other jobs; the 6.0.1 STG runs ran under a different load, so the runtime ratio is only indicative.**")
    w("")
    w(_md_table(_gap_budget_table(res["G_diag"])))
    w("")
    n += 1
    w("The number of true-cost evaluations does not change (43), but each one now fits three selectors instead of one, and the L1 branch adds 50 FISTA iterations per Monte Carlo draw. Under a shared load STG-DualProxy took 6 to 13 minutes per seed, still well below the 1000 to 2050 evaluations of SA and GA with the cheap ANOVA check (Section 3.3).")
    w("")
    w("### 6.6 Verdict")
    w("")
    for line in _gap_text_verdict(res, rows):
        w(line)
    w("")
    return n


def _gap_get(rows: pd.DataFrame, track: str, k, cost: str, tag: str) -> pd.Series:
    kk = -1 if k is None else k
    return rows.loc[(rows["track"] == track) & (rows["k"].fillna(-1) == kk) & (rows["cost"] == cost)
                    & (rows["tag"] == tag)].iloc[0]


def _shift_table(res: dict) -> pd.DataFrame:
    """Strongest-selector AUC_AFTER_FS and AUC_all on test (search split) vs. holdout, seed means."""
    rows = []
    for track, k, cost in GAP_CASES:
        for tag, (method, _, label) in VARIANTS.items():
            df = res["G"].get((track, k, cost, tag))
            if df is None:
                continue
            s = _seed_strongest(df, method, 0.90 if k is None else 0.85)
            rows.append({"Case": _case_label(track, k, cost), "Variant": label,
                         "AUC_AFTER_FS test -> holdout": f"{s['fs_test'].mean():.3f} -> {s['fs'].mean():.3f} ({s['fs'].mean() - s['fs_test'].mean():+.3f})",
                         "AUC_all test -> holdout": f"{s['auc_all_test'].mean():.3f} -> {s['auc_all'].mean():.3f} ({s['auc_all'].mean() - s['auc_all_test'].mean():+.3f})",
                         "Hard seeds test / holdout": f"{int(s['hard_test'].sum())} / {int(s['hard'].sum())}"})
    return pd.DataFrame(rows)


def _gap_shift_stats(res: dict) -> dict:
    fs, al = [], []
    for (track, k, cost, tag), df in res["G"].items():
        if tag == "base" or cost == "legacy":
            continue
        s = _seed_strongest(df, VARIANTS[tag][0], 0.90 if k is None else 0.85)
        fs.append(s["fs"].mean() - s["fs_test"].mean())
        al.append(s["auc_all"].mean() - s["auc_all_test"].mean())
    return {"fs_lo": min(fs), "fs_hi": max(fs), "fs_mean": float(np.mean(fs)), "all_lo": min(al), "all_hi": max(al)}


def _gap_key_results(res: dict) -> list[str]:
    if not res["G"]:
        return []
    rows = _gap_rows(res)
    g = lambda *a: _gap_get(rows, *a)  # noqa: E731
    st = _gap_shift_stats(res)
    m1b, m1m, m1d = g("model2", None, "v1", "base"), g("model2", None, "v1", "mc"), g("model2", None, "v1", "dp")
    m2b, m2m = g("model2", None, "v2", "base"), g("model2", None, "v2", "mc")
    mlb, mld = g("model2", None, "legacy", "base"), g("model2", None, "legacy", "dp")
    p10, b10, p20 = g("pcmac", 10, "v1", "dp"), g("basehock", 10, "v1", "mc"), g("pcmac", 20, "v1", "mc")
    n_adv = int((rows.loc[rows["tag"] != "base", "verdict"] == "adversarial").sum())
    n_new = int((rows["tag"] != "base").sum())
    p_max = rows.loc[rows["tag"] != "base", "p_hold"].max()
    return [
        f"- **Phase 6.0.2: the multi-selector proxy closes the in-loop proxy gap on the search split, but not on holdout.** With the 3-selector check, every size-neutral STG-MultiCheck and STG-DualProxy mask is Hard on test. On the holdout split, Madelon $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ (winner selector) falls from {m1b['fs']:.3f} (STG 6.0.1) to {m1m['fs']:.3f} (MultiCheck) and {m1d['fs']:.3f} (DualProxy) under $\\mathrm{{Cost}}_1$, and from {m2b['fs']:.3f} to {m2m['fs']:.3f} under $\\mathrm{{Cost}}_2$, with N = 121 to 202. This is still above 0.70, so no size-neutral Madelon mask is Hard on holdout. The rest of the gap is a **test-to-holdout gap**: masks chosen to sit just under 0.70 on the search split rise by {st['fs_lo']:.2f} to {st['fs_hi']:.2f} (mean {st['fs_mean']:.2f}) in strongest-selector $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ on unseen data (Section 6).",
        f"- **Real data: the FS part of the criterion holds with N >= 100, but the full-feature AUC does not.** The 6.0.1 STG was already close on two cases (PCMAC k = 10: {g('pcmac', 10, 'v1', 'base')['fs']:.3f}; BASEHOCK k = 10: {g('basehock', 10, 'v1', 'base')['fs']:.3f}). PCMAC k = 10 (DualProxy: holdout $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ = {p10['fs']:.3f}, N = {p10['N']:.0f}, $\\mathrm{{AUC}}_{{\\mathrm{{Pseudo\\_GT}}}}$ = {p10['gt']:.3f}) and BASEHOCK k = 10 (MultiCheck: {b10['fs']:.3f}, N = {b10['N']:.0f}, {b10['gt']:.3f}) meet the FS and oracle conditions, but the full-feature classifier is at {p10['auc_all']:.3f} and {b10['auc_all']:.3f} on holdout. The only size-neutral case that is Hard on holdout (seed means) is PCMAC k = 20 with STG-MultiCheck, and only at N = {p20['N']:.0f} ± {p20['N_std']:.0f} (two of three seeds at the N = 50 floor).",
        f"- **Legacy cost: DualProxy gives the hardest Madelon dataset so far, but hurts on real data.** Madelon, N = 50, holdout $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ = {mld['auc_all']:.3f}, $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ = {mld['fs']:.3f}, $\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ = {mld['gt']:.3f}, Hard in 3 of 3 seeds (STG 6.0.1: {mlb['auc_all']:.3f} / {mlb['fs']:.3f} / {mlb['gt']:.3f}). On PCMAC k = 10 and BASEHOCK (k = 10, 20), the legacy DualProxy masks lose the Hard status of the 6.0.1 masks (PCMAC k = 20 stays Hard), because $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ rises to 0.72 to 0.76.",
        f"- **Every new mask is adversarial.** All {n_adv} of {n_new} new case x variant runs beat their 20 size-matched random controls on holdout (Fisher p <= {_fmt_p(p_max)}).",
    ]


def _gap_text_results(res: dict, rows: pd.DataFrame) -> list[str]:
    g = lambda *a: _gap_get(rows, *a)  # noqa: E731
    same = [f"{_case_label(t, k, c)}" for (t, k, c) in GAP_CASES
            if abs(g(t, k, c, "mc")["fs"] - g(t, k, c, "base")["fs"]) < 1e-9 and g(t, k, c, "mc")["N"] == g(t, k, c, "base")["N"]]
    return [
        f"(1) **In the loop the gap is closed.** Every STG-MultiCheck and STG-DualProxy mask under $\\mathrm{{Cost}}_1$ is Hard on test, and the in-loop check now sees the same selectors as the report. The 6.0.1 STG masks were not Hard on test on Madelon ($\\mathrm{{Cost}}_1$ and $\\mathrm{{Cost}}_2$) and on BASEHOCK k = 20.",
        f"(2) **On holdout the gap is smaller but still there.** Madelon: under $\\mathrm{{Cost}}_1$ the winner-selector $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ goes {g('model2', None, 'v1', 'base')['fs']:.3f} -> {g('model2', None, 'v1', 'mc')['fs']:.3f} -> {g('model2', None, 'v1', 'dp')['fs']:.3f} (STG -> MultiCheck -> DualProxy); under $\\mathrm{{Cost}}_2$ {g('model2', None, 'v2', 'base')['fs']:.3f} -> {g('model2', None, 'v2', 'mc')['fs']:.3f} -> {g('model2', None, 'v2', 'dp')['fs']:.3f}. $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ and $\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ are fine (0.56 to 0.65 and above 0.96); only $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ misses, by 0.03 to 0.07. On the real datasets the picture turns around: $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ is at or below 0.70 in most size-neutral cases (PCMAC k = 10 DualProxy {g('pcmac', 10, 'v1', 'dp')['fs']:.3f}, BASEHOCK k = 10 MultiCheck {g('basehock', 10, 'v1', 'mc')['fs']:.3f}, BASEHOCK k = 20 DualProxy {g('basehock', 20, 'v1', 'dp')['fs']:.3f}), but the full-feature classifier stays at 0.69 to 0.75 on holdout (the exception is PCMAC k = 20 MultiCheck, {g('pcmac', 20, 'v1', 'mc')['auc_all']:.3f}, at N = {g('pcmac', 20, 'v1', 'mc')['N']:.0f}). On real data the remaining obstacle is $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$, not $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$.",
        f"(3) **The ablation.** STG-MultiCheck returns exactly the 6.0.1 mask when that mask already passed the 3-selector check ({'; '.join(same)}): the stricter check only changes the result when ANOVA was fooled and another selector was not. Where it changes the mask, it lowers holdout $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ by 0.01 to 0.09, usually with fewer kept samples. The L1 branch of DualProxy changes the gradient itself. It helps on Madelon $\\mathrm{{Cost}}_1$ and legacy, PCMAC k = 10 and BASEHOCK k = 20 ($\\mathrm{{Cost}}_1$), and it hurts on Madelon $\\mathrm{{Cost}}_2$, PCMAC k = 20 and BASEHOCK k = 10 ($\\mathrm{{Cost}}_1$) and in three of the four real legacy cases. **Neither variant dominates.** A larger part of the gain comes from the stricter mask choice than from the new gradient term.",
        f"(4) **Kept N.** Under $\\mathrm{{Cost}}_1$ / $\\mathrm{{Cost}}_2$ the Madelon and PCMAC masks keep N >= 100 in every variant except PCMAC k = 20 MultiCheck ({g('pcmac', 20, 'v1', 'mc')['N']:.0f} ± {g('pcmac', 20, 'v1', 'mc')['N_std']:.0f}: the stricter check pushes the rank sweep down to the N = 50 floor in two seeds). DualProxy keeps fewer samples on BASEHOCK ({g('basehock', 10, 'v1', 'dp')['N']:.0f} and {g('basehock', 20, 'v1', 'dp')['N']:.0f} for k = 10 / 20), below the N >= 100 target.",
    ]


def _gap_text_selectors(res: dict, rows: pd.DataFrame) -> list[str]:
    return [
        "**The linear leak is closed; the residual moves to the other selectors.** On Madelon $\\mathrm{Cost}_2$ the 6.0.1 STG mask leaked mainly through LinearSVC (0.822 on holdout). With the stricter check LinearSVC falls to 0.678 (MultiCheck) and 0.694 (DualProxy), and the strongest selector becomes ExtraTrees importance or ANOVA (0.71 to 0.77). On Madelon $\\mathrm{Cost}_1$, DualProxy lowers ExtraTrees from 0.784 to 0.735 and LinearSVC from 0.745 to 0.705. On Madelon no selector is clearly below 0.70 on holdout, and the three selectors now sit close together: the masks are no longer 'blind' for one selector only, but none of them is fully blinded either. ExtraTrees importance has no differentiable proxy in the loss, so only the true-cost check protects against it. GT recall stays low for all selectors (at most 0.35 of the GT on test), so the selectors that still work do so through non-GT features that are correlated with the label on the hardened mask, not through the planted signal.",
    ]


def _gap_text_curve(res: dict) -> str:
    return ("The new branch does what it is meant to do. At the start the two soft selectors give the same AUC (about 0.90). "
            "After 30 steps the soft ANOVA branch is already at 0.71, while the soft L1-LinearSVC branch is still at 0.83: "
            "in this phase the L1 branch is the binding term of the max and drives the gradient. "
            "From about step 60 both branches are below the 0.65 target, the loss is 0, and the mask stays at about 127 to 129 samples. "
            "The first true-feasible mask (step 60, N = 129, true 3-selector $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}}$ = 0.681 on test) is the one returned: "
            "under $\\mathrm{Cost}_1$ every feasible mask has cost 0, so later masks with a lower AUC (0.650 at step 80) do not replace it. "
            "On holdout this mask reaches 0.724 (ANOVA). This tie rule is part of the reason why the masks sit just under 0.70 on test.")


def _gap_text_shift(res: dict) -> str:
    st = _gap_shift_stats(res)
    return (f"For the size-neutral MultiCheck and DualProxy masks, the strongest-selector $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ rises by {st['fs_lo']:+.3f} to {st['fs_hi']:+.3f} from test to holdout (mean {st['fs_mean']:+.3f}), and $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ by {st['all_lo']:+.3f} to {st['all_hi']:+.3f}. "
            "The masks are chosen by a hard 0.70 test on one split of 200 to 400 samples. Of all masks that STG proposes, the search keeps one that passes this test, and such a mask is, on average, a little luckier on that split than on new data (selection bias, the same effect as overfitting a validation set). "
            "A mask that sits at 0.68 on test therefore lands at about 0.73 on holdout. Before 6.0.2 this effect was hidden behind the larger proxy gap. Now it is the main obstacle, on Madelon for $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}}$ and on real data for $\\mathrm{AUC}_{\\mathrm{all}}$. "
            "Two direct fixes follow: a safety margin in the true-cost check (accept a mask only below, say, 0.65 on test, as the surrogate loss already does), and a hold-in split (train the gates on one half of the test split and accept masks on the other half). Both are cheap for STG.")


def _gap_text_verdict(res: dict, rows: pd.DataFrame) -> list[str]:
    g = lambda *a: _gap_get(rows, *a)  # noqa: E731
    sz = rows.loc[(rows["cost"] != "legacy") & (rows["tag"] != "base")]
    spec = sz.loc[(sz["fs"] <= THRESHOLD) & (sz["gt"] >= sz["min_gt"]) & (sz["N"] >= 100)]
    spec_txt = "; ".join(f"{_case_label(r.track, None if pd.isna(r.k) else int(r.k), r.cost)} {r.label} ({r.fs:.3f}, N = {r.N:.0f}, AUC_all {r.auc_all:.3f})" for r in spec.itertuples())
    return [
        "**Answer to the Phase 6.0.2 question.** The criterion asks for holdout $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}} \\le 0.70$ under $\\mathrm{Cost}_1$ / $\\mathrm{Cost}_2$ with N >= 100 and a strong oracle.",
        "",
        f"- **Madelon: not reached.** The best size-neutral masks are at 0.731 (MultiCheck, $\\mathrm{{Cost}}_2$, N = {g('model2', None, 'v2', 'mc')['N']:.0f}) and 0.735 (DualProxy, $\\mathrm{{Cost}}_1$, N = {g('model2', None, 'v1', 'dp')['N']:.0f}), with $\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ >= 0.968. The gap to 0.70 shrank from 0.08 to 0.12 (STG 6.0.1) to 0.03 to 0.07.",
        f"- **Real data: the FS and oracle conditions hold with N >= 100 in {len(spec)} case(s)**: {spec_txt}. The PCMAC MultiCheck mask is the unchanged 6.0.1 mask; the new contributions are DualProxy on PCMAC and MultiCheck on BASEHOCK (from 0.701). None of them is fully Hard, because $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ on holdout is above 0.70. The only size-neutral case that is Hard on holdout, PCMAC k = 20 MultiCheck, has N = {g('pcmac', 20, 'v1', 'mc')['N']:.0f} on average and reaches it through two seeds at N = 50.",
        "- **The proxy gap of Section 3.5 is closed in the loop, and the leak through LinearSVC is gone.** What remains is a test-to-holdout gap of about 0.05, the same size as the remaining distance to 0.70. The next step is therefore not a better FS proxy, but a stricter acceptance rule on the search split (margin or hold-in split, Section 7.3).",
        "- **Legacy cost.** DualProxy makes Madelon harder still (the lowest holdout AUC_all and AUC_AFTER_FS of any Hard mask so far, with AUC_gt 0.938), but on real data it is worse than the 6.0.1 STG in three of four cases. The legacy STG results of Section 5.3 remain the best real-data results.",
    ]


def _markdown(res: dict, md_dir: Path, plots: Path) -> str:
    rel = lambda p: os.path.relpath(p, md_dir)  # noqa: E731
    A, m1, m2, m3 = res["A_sum"], ("model1", "v1"), ("model2", "v1"), ("model3", "v1")
    stg1, stg2, stg3 = _r(res, m1, "Sample STG"), _r(res, m2, "Sample STG"), _r(res, m3, "Sample STG")
    t_stg1, t_stg2, t_stg3 = _t(res, m1, "STG"), _t(res, m2, "STG"), _t(res, m3, "STG")
    ga_lg = _r(res, ("model2", "legacy"), "Genetic Algorithm")
    ga_v1, ga_v2 = _r(res, m2, "Genetic Algorithm"), _r(res, ("model2", "v2"), "Genetic Algorithm")
    t_ga_v2 = _t(res, ("model2", "v2"), "GA")
    t_ga_lg2 = _t(res, ("model2", "legacy"), "GA")
    lg = {t: _r(res, (t, "legacy"), "Sample STG") for t in TRACKS}
    t_lg = {t: _t(res, (t, "legacy"), "STG") for t in TRACKS}
    cr = res["cost_rows"]
    n_mean = lambda track, cost, m: float(cr.loc[(cr.track == track) & (cr.cost == cost) & (cr.method == m), "N"].iloc[0])  # noqa: E731
    core, sec = res.get("grid_core"), res.get("grid_secondary")
    rp = res["repro"]
    n_stg_adv = sum(_verdict(res["A_tests"][k], "STG") == "adversarial" for k in res["A_tests"])
    hard_hold = cr.loc[cr["hard_hold"].astype(bool)]
    real_lg_hard = [k for k, s in res["CL_sum"].items() if s.set_index("method").loc["Sample STG", "hard_holdout"]]
    out: list[str] = []
    w = out.append

    w("# Report 6.0.2: Continuous Sample Gating, Closing the In-Loop Proxy Gap, a Complete Cost-Function Comparison and Real-World Hardening")
    w("")
    w("Phase 6.0.2 extends Report 6.0.1, whose structure, theory and cross-track results are kept unchanged (all Phase 6.0.0 and 6.0.1 runs are reused). New: STG-DualProxy, a Sample STG with a soft L1-LinearSVC term next to the soft ANOVA term in the gate loss and a 3-selector true-cost check (Section 2.4), evaluated on Madelon and on PCMAC / BASEHOCK against the Report 6.0.1 STG (Section 6). Report 6.0.1 added the legacy cost (+selected_N) as a third cost arm and Model 3 (sparse linear).")
    w("")
    # ------------------------------------------------------------------ 1
    w("## 1. Executive Summary and Innovations of Phase 6.0.2")
    w("")
    w("### 1.1 What is new")
    w("")
    w(GAP_NEW_BULLET)
    w("- **Continuous Sample STG (new optimizer, Phase 6.0.0).** One stochastic gate per training sample, trained by gradient descent on a differentiable surrogate of the hardening cost. The true ExtraTrees cost is used only to pick the final mask (Section 2.2).")
    w(r"- **Three cost functions, side by side (6.0.1).** $\mathrm{Cost}_1$ (size-neutral), $\mathrm{Cost}_2$ (reward of 0.5 per kept sample) and the legacy Report 4 / 5 cost ($+\text{selected\_N}$), each with Peeling, SA, GA and STG and 20 size-matched controls per method.")
    w("- **Model 3 (6.0.1).** The sparse linear model with signed coefficients of Report 5 is now part of the Phase 6 benchmark, under all three costs.")
    w(f"- **Reproduction check (6.0.1).** The legacy arm re-runs SA, GA and Peeling with the Report 5 evaluator, seeds and random streams. Kept N is identical and every AUC agrees within {rp['max_abs_diff_auc'].max():.0e} (ExtraTrees thread order), so Report 5 is reproduced inside the Phase 6 harness.")
    w("- **Madelon phase diagram (6.0.0).** 32 cells (class_sep x n_informative) plus 57 one-factor cells, 3 seeds each.")
    w("- **Real-world benchmark.** RELATHE, PCMAC and BASEHOCK with a Pseudo-GT of k = 10 or 20 features, now under $\\mathrm{Cost}_1$ and the legacy cost.")
    w("")
    w("### 1.2 Key results")
    w("")
    for line in _gap_key_results(res):
        w(line)
    w(f"- **STG is the only method that is adversarial under every cost.** It is adversarial (harder than random subsets of the same size, on the unseen holdout split) in {n_stg_adv} of {len(res['A_tests'])} synthetic track x cost cases. SA is adversarial only once (Model 3, $\\mathrm{{Cost}}_1$), GA only on Madelon with $\\mathrm{{Cost}}_2$ (holdout Fisher p = {_fmt_p(t_ga_v2['fisher_p'])}).")
    w(f"- **The legacy cost gives the first Hard holdout results, but only at N = 50.** With $+\\text{{selected\\_N}}$ every optimizer goes to the N = 50 floor, STG included (N = {lg['model1']['dataset_size_n_mean']:.0f} / {lg['model2']['dataset_size_n_mean']:.0f} / {lg['model3']['dataset_size_n_mean']:.0f} on Models 1 / 2 / 3). On Madelon, the legacy STG mask is **Hard on test and on holdout**: holdout $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ = {lg['model2']['auc_all_holdout_mean']:.3f}, $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ = {lg['model2']['auc_after_fs_holdout_mean']:.3f}, $\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ = {lg['model2']['auc_gt_all_holdout_mean']:.3f}. Random masks of the same size reach {t_lg['model2']['auc_ctrl']:.3f} (Fisher p = {_fmt_p(t_lg['model2']['fisher_p'])}), so this is selection, not only small size. The mask is Hard on holdout in each of the 3 seeds (strongest selector at most 0.62). No earlier method or report reached the Hard criterion on holdout.")
    w(f"- **Real data: legacy STG is Hard on holdout in {len(real_lg_hard)} of {len(res['CL_sum'])} dataset x k cases** (BASEHOCK and PCMAC, k = 10 and 20), again at N = 50 and again adversarial against size-matched controls. RELATHE still fails because its Pseudo-GT is below the 0.85 floor.")
    w(f"- **The trade-off.** The size-neutral costs keep 2 to 3.5 times more samples (STG: about {stg1['dataset_size_n_mean']:.0f} / {stg2['dataset_size_n_mean']:.0f} / {stg3['dataset_size_n_mean']:.0f} of the pools) and give a larger *selection share* of the drop (83 to 94% for STG, against 23 to 62% with the legacy cost), but no 6.0.1 mask is fully Hard. The in-loop FS check uses ANOVA only, and LinearSVC still recovers the signal (Section 3.5; Phase 6.0.2 addresses this in Section 6). The legacy cost reaches Hard by combining real adversarial selection with the small-sample effect of N = 50.")
    w(f"- **Model 3 is the most size-driven model.** With the legacy cost, SA and GA are Hard on test at N = 50, but random masks of the same size are almost as hard (verdict: size), as in Report 5. Without the size pressure, STG still lowers holdout $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ from {_r(res, m3, 'Baseline')['auc_after_fs_holdout_mean']:.3f} to {stg3['auc_after_fs_holdout_mean']:.3f} at N = {stg3['dataset_size_n_mean']:.0f}, against {t_stg3['auc_ctrl']:.3f} for random masks (Fisher p = {_fmt_p(t_stg3['fisher_p'])}).")
    if core is not None:
        lo_a = int((core.loc[core["class_sep"] <= 1.0, "regime"] == "A").sum())
        hi_a = int((core.loc[core["class_sep"] > 1.0, "regime"] == "A").sum())
        w(f"- **Phase transition (Madelon, 6.0.0).** The hardening window is mainly at low separation: {lo_a} of 8 cells with class_sep <= 1.0 are in the 'adversarial window', against {hi_a} of 24 cells with class_sep >= 1.2. A larger pool (500 samples) opens the window again.")
    w("")
    w("### 1.3 Answer to the STG proposal")
    w("")
    w("The idea works and we implemented it (`src/sample_gating.py`). One change was needed: the gates cannot learn from the true cost, because ExtraTrees and AUC have no gradient. The gates therefore learn from a closed-form, sample-weighted kernel ridge surrogate of the same cost, and every candidate mask is re-scored with the true cost. STG is also cheap: about 43 true-cost evaluations and 40 to 95 seconds per seed, against 1000 evaluations (SA) and 2050 (GA) and 400 to 940 seconds each.")
    w("")
    w(METHOD_TEXT)
    # ------------------------------------------------------------------ 3
    w("## 3. Synthetic Benchmark Results (Part A)")
    w("")
    n = 2
    for track in TRACKS:
        for cost in ("v1", "v2"):
            if (track, cost) not in A:
                continue
            w(f"**Table {n}. {TRACKS[track]}, {COSTS[cost]}: seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**")
            w("")
            w(_md_table(_method_table(A[(track, cost)])))
            w("")
            n += 1
    w(f"Baselines: Model 1 has $\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ = {_r(res, m1, 'Baseline')['auc_gt_all_mean']:.3f} at full N, just below the 0.90 floor (as in Reports 4 and 5). Model 2 is easy for FS ({_r(res, m2, 'Baseline')['auc_after_fs_mean']:.3f}). Model 3 is the easiest for FS ({_r(res, m3, 'Baseline')['auc_after_fs_mean']:.3f}, LinearSVC) and has the weakest full-feature classifier ($\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ = {_r(res, m3, 'Baseline')['auc_all_mean']:.3f}). The full per-method tables for the legacy cost are in Appendix C.")
    w("")
    w(f"![Figure 1. Part A on the unseen holdout split, all tracks (rows) and costs (columns). Solid bars: method mask; hatched bars: mean of 20 random masks with the same N and class balance. Green line: Baseline. N under each pair: kept samples.]({rel(plots / 'partA_holdout_controls.png')})")
    w("")
    w("### 3.1 Size-matched controls and verdicts")
    w("")
    for track in TRACKS:
        blocks = [(TRACKS[track], COSTS[c], res["A_tests"][(track, c)]) for c in COSTS if (track, c) in res["A_tests"]]
        w(f"**Table {n}. {TRACKS[track]}: method vs. its size-matched random control (strongest-selector AUC_AFTER_FS). Fisher p combines the 3 per-seed empirical p-values (minimum possible 0.006).**")
        w("")
        w(_md_table(_test_table_fmt(blocks).drop(columns="Track")))
        w("")
        n += 1
    w(f"**STG is adversarial in {n_stg_adv} of {len(res['A_tests'])} cases** and test-only in the remaining one (Model 1, $\\mathrm{{Cost}}_2$). On Madelon its holdout Fisher p is the smallest possible value (0.006) under all three costs: in every seed, the STG mask is harder than all 20 random masks. **SA** is adversarial only on Model 3 with $\\mathrm{{Cost}}_1$. **GA** is adversarial on Madelon with $\\mathrm{{Cost}}_2$; with the legacy cost it is borderline (test p = {_fmt_p(_t(res, ('model2', 'legacy'), 'GA', 'test')['fisher_p'])}, holdout p = {_fmt_p(t_ga_lg2['fisher_p'])}). Report 5 gave holdout p = 0.036 for the same GA masks; the difference comes only from a different random draw of the 20 controls (Phase 6 draws the Peeling controls first from the same random stream), so this verdict is not stable. **Random Peeling** is never different from its control, as expected.")
    w("")
    w("### 3.2 Sample-size collapse under the three costs")
    w("")
    w(f"![Figure 2. Kept samples N per optimizer and cost function (mean ± std, 3 seeds).]({rel(plots / 'cost_vs_n.png')})")
    w("")
    w(f"With the legacy cost, GA goes to the N = 50 floor on all three models, and STG does the same ({lg['model1']['dataset_size_n_mean']:.0f} / {lg['model2']['dataset_size_n_mean']:.0f} / {lg['model3']['dataset_size_n_mean']:.0f}): its loss rewards every closed gate. SA reaches the floor only in the seeds where it finds a feasible mask. With $\\mathrm{{Cost}}_1$ GA keeps {n_mean('model1', 'v1', 'Genetic Algorithm'):.0f} / {n_mean('model2', 'v1', 'Genetic Algorithm'):.0f} / {n_mean('model3', 'v1', 'Genetic Algorithm'):.0f} (Models 1 / 2 / 3), with $\\mathrm{{Cost}}_2$ {n_mean('model1', 'v2', 'Genetic Algorithm'):.0f} / {n_mean('model2', 'v2', 'Genetic Algorithm'):.0f} / {n_mean('model3', 'v2', 'Genetic Algorithm'):.0f}. GA still removes about half of the pool under $\\mathrm{{Cost}}_1$, because its random initial population keeps about 50% of the samples, and nothing pushes it back up. STG starts with all gates open and stops as soon as the surrogate constraints hold, so under $\\mathrm{{Cost}}_1$ it keeps {stg1['dataset_size_n_mean']:.0f} / {stg2['dataset_size_n_mean']:.0f} / {stg3['dataset_size_n_mean']:.0f}. SA keeps even more, but mostly because it often never reaches feasibility and stays near the full pool.")
    w("")
    w("### 3.3 Optimizer budget")
    w("")
    w(f"**Table {n}. True-cost evaluations, runtime per seed (one process; the machine was shared by 30 to 60 jobs, so times are only comparable within a run), and seeds where the best mask is feasible in the search loop.**")
    w("")
    w(_md_table(_budget_table(res["diag"])))
    w("")
    n += 1
    w("STG needs about 48 times fewer true-cost evaluations than GA and is 8 to 20 times faster in wall-clock time. In-loop feasibility uses the fast ANOVA check, not the full 3-selector evaluation of the tables.")
    w("")
    w("### 3.4 How STG trains")
    w("")
    w(f"![Figure 3. Sample STG on Madelon (Cost_1, seed 42). Left: surrogate soft AUC (dashed) and true ExtraTrees AUC of the thresholded mask (dots). Right: expected and actual number of open gates.]({rel(plots / 'stg_training_curve.png')})")
    w("")
    w("The surrogate follows the direction of the true AUCs: in the first 50 steps the true $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}}$ falls from 0.96 to 0.70 and the surrogate from 0.89 to 0.62, while $\\mathrm{AUC}_{\\mathrm{gt}}$ stays near 0.97. The surrogate is about 0.08 lower than the trees; the 0.05 safety margin in the loss absorbs most of this offset. The gates close until the constraints are met, then the loss is 0 and the mask stops changing at about 150 samples. Under $\\mathrm{Cost}_1$ nothing pushes further down, which is the intended size-neutral behaviour. Under the legacy cost the size term keeps closing gates until the N = 55 target of the loss, and the rank sweep then picks a mask near N = 50.")
    w("")
    w("### 3.5 Why no size-neutral mask is fully Hard: the in-loop proxy gap")
    w("")
    w(f"The in-loop cost estimates $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ with ANOVA only (as in Reports 4 and 5). With the legacy cost, the extra pressure towards N = 50 makes the mask so small that all selectors fail. Without it, the optimizers find the cheapest masks that fool ANOVA, and the other selectors still work: on Madelon STG gives ANOVA-feasible masks in every seed, but the winner selector reaches {stg2['auc_after_fs_mean']:.3f} on test. On Models 1 and 3, LinearSVC is the winner selector for almost every method, and it stays at 0.74 to 0.92 on holdout. The fix is direct: use the maximum over the three selectors inside the loop (STG can use a soft L1-linear surrogate in addition to soft ANOVA). Phase 6.0.2 implements this fix for STG (Section 2.4) and tests it in Section 6.")
    w("")
    w("### 3.6 Complete cost-function comparison")
    w("")
    w(f"**Table {n}. All methods under the three costs, holdout split (seed means; Hard column: test / holdout; verdict from Section 3.1). Random Peeling does not use the cost and is listed once per cost only for completeness.**")
    w("")
    w(_md_table(_cross_cost_table(res).loc[lambda d: d["Method"] != "Random Peeling"]))
    w("")
    n += 1
    hh = ", ".join(f"{METHODS[r.method][0]} / {TRACKS[r.track]} / {COSTS[r.cost]}" for r in hard_hold.itertuples()) or "none"
    w(f"**Reading the comparison.** (1) **Hard on holdout (seed means):** only {hh}. (2) **The legacy cost works through two effects at once.** At N = 50 the random control masks are already much harder than the Baseline (for example Madelon: Baseline {_t(res, ('model2', 'legacy'), 'STG')['auc_base']:.3f}, random 50-sample masks {t_lg['model2']['auc_ctrl']:.3f}), and STG adds a large selection effect on top ({t_lg['model2']['auc_opt']:.3f}). For SA and GA the selection effect is small and not significant on Models 1 and 3. (3) **The size-neutral costs isolate the selection effect.** STG's selection share of the holdout drop is 83 to 94% under $\\mathrm{{Cost}}_1$ / $\\mathrm{{Cost}}_2$ on all models, but the absolute drop is smaller, and the GT oracle stays higher (0.90 to 0.98, against 0.86 to 0.95 with the legacy cost). (4) **Size reward vs. size-neutral** ($\\mathrm{{Cost}}_2$ vs. $\\mathrm{{Cost}}_1$): the size reward keeps 10 to 50 more samples and weakens STG a little (higher $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ in all three models), but it makes GA adversarial on Madelon. **Which cost to use** depends on the goal: for a benchmark that must be Hard now, the legacy cost with STG; for a benchmark where the hardness must come from the choice of samples and not from their number, $\\mathrm{{Cost}}_1$ with a stronger in-loop FS check.")
    w("")
    w("### 3.7 Model 3 (sparse linear, signed beta)")
    w("")
    b3 = _r(res, m3, "Baseline")
    sa3 = _r(res, m3, "Simulated Annealing")
    t_sa3 = _t(res, m3, "SA")
    w(f"Model 3 has independent Gaussian features, so the 5 active features are the only signal and each one has a clear marginal effect. The Baseline is easy for FS ({b3['auc_after_fs_holdout_mean']:.3f} on holdout with LinearSVC, recall 1.0) and the GT oracle is strong ({b3['auc_gt_all_holdout_mean']:.3f}). "
      f"**Legacy cost:** SA and GA reach N = 50 and are Hard on test, but not on holdout ($\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ falls to 0.88 to 0.89) and not different from random 50-sample masks: at N = 50 the 5000-dimensional linear problem is already in the hard regime for FS (Report 5, Section 5.3). STG at N = {lg['model3']['dataset_size_n_mean']:.0f} is adversarial (p = {_fmt_p(t_lg['model3']['fisher_p'])}) but loses the GT oracle on holdout ({lg['model3']['auc_gt_all_holdout_mean']:.3f}). "
      f"**Size-neutral cost** ($\\mathrm{{Cost}}_1$): STG lowers holdout $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ to {stg3['auc_after_fs_holdout_mean']:.3f} at N = {stg3['dataset_size_n_mean']:.0f}, with $\\mathrm{{AUC}}_{{\\mathrm{{gt}}}}$ = {stg3['auc_gt_all_holdout_mean']:.3f}, exactly at the 0.90 floor. The seed spread is large: the strongest-selector values per seed are 0.63, 0.74 and 0.92 (seed 44 is not hardened at all). SA becomes adversarial here for the first time ({t_sa3['auc_opt']:.3f} vs. {t_sa3['auc_ctrl']:.3f}, p = {_fmt_p(t_sa3['fisher_p'])}), but at N = {sa3['dataset_size_n_mean']:.0f} its effect is small. "
      "The signed coefficients do not change this picture: with independent features the sign of $\\beta^*_j$ does not change the marginal signal of feature j (Report 5, Section 4.6).")
    w("")
    # ------------------------------------------------------------------ 4
    if core is not None:
        w("## 4. Madelon Phase Transition and Sensitivity Analysis (Part B)")
        w("")
        w("This part is unchanged from Report 6.0.0 ($\\mathrm{Cost}_1$ only).")
        w("")
        w("**Protocol.** Each cell and seed regenerates Madelon (pool / test / holdout = 250 / 250 / 250, P = 2000, flip_y = 0.01, 2 clusters per class, no redundant features unless varied; GT = informative features, k = n_informative). We run the Baseline, Sample STG (200 steps) and a short GA (20 x 10), all with $\\mathrm{Cost}_1$. A cell-seed is a **success** if one of the two masks is Hard with the *strongest* selector (stricter than the winner rule). Regimes: **W** = GT oracle below 0.90 at full N (the generator itself is too hard); **T** = already Hard at full N; **A** = adversarial window (success in at least 2 of 3 seeds on test); **R** = resistant.")
        w("")
        w(f"![Figure 4. Madelon phase diagram, mean of 3 seeds. Top: Baseline FS recovery and GT oracle. Bottom left: best hardened AUC_AFTER_FS on holdout; bottom right: success rate on test, with the regime letter.]({rel(plots / 'madelon_phase_diagram.png')})")
        w("")
        w(f"**Table {n}. Core grid: regime (success rate test / holdout), 3 seeds per cell.**")
        w("")
        w(_md_table(_grid_core_table(core)))
        w("")
        n += 1
        w(_phase_text(core))
        w("")
    if sec is not None:
        w(f"![Figure 5. One-factor sweeps at n_informative = 10. Dashed: Baseline AUC_AFTER_FS (test). Solid: best hardened mask on holdout. Dotted red: 0.70.]({rel(plots / 'madelon_secondary_sweeps.png')})")
        w("")
        w(f"**Table {n}. One-factor sweeps (n_informative = 10). Baseline strongest AUC_AFTER_FS / AUC_gt, and regime with success rate (test / holdout).**")
        w("")
        w(_md_table(_grid_secondary_table(sec)))
        w("")
        n += 1
        w(_secondary_text(sec))
        w("")
        w("**Parameters not swept.** `n_repeated` (exact copies, which only add duplicate GT columns), `hypercube` (fixed to True by our generator), `shift` / `scale` (trees are invariant to them), and `weights` (class imbalance, already limited by the 0.40 balance constraint).")
        w("")
    # ------------------------------------------------------------------ 5
    if res["C_sum"]:
        w("## 5. Real-World Benchmark Results (Part C)")
        w("")
        w("**Setup.** RELATHE (1427 x 4322), PCMAC (1943 x 3289) and BASEHOCK (1993 x 4862) are binary bag-of-words text datasets. For each seed: pool 400, test 400, holdout = the rest (627 to 1193 samples). The **Pseudo-GT** is the top-k feature set (k = 10 or 20) of the full-data selector with the best 5-fold CV AUC (ExtraTrees importance, L1-LinearSVC or mutual information). It is fixed over seeds. Methods: Baseline, Random Peeling, SA, GA and STG with $\\mathrm{Cost}_1$ (Sections 5.1 to 5.2) and with the legacy cost (Section 5.3), oracle floor $\\mathrm{AUC}_{\\mathrm{Pseudo\\_GT}} \\ge 0.85$, and 20 size-matched controls each.")
        w("")
        w(f"**Table {n}. Pseudo-GT extraction and baseline oracle check.**")
        w("")
        w(_md_table(_pgt_table(res)))
        w("")
        n += 1
        w("### 5.1 Size-neutral cost (Cost_1)")
        w("")
        w(f"**Table {n}. Real-world hardening with Cost_1 on the holdout split (seed means ± std). Recall: fraction of the Pseudo-GT that the winner selector finds.**")
        w("")
        w(_md_table(_real_table(res)))
        w("")
        n += 1
        w(f"![Figure 6. Real-world hardening with Cost_1 on holdout (mean of 3 seeds): AUC_all, strongest-selector AUC_AFTER_FS and AUC_Pseudo_GT per method.]({rel(plots / 'realworld_holdout.png')})")
        w("")
        w(f"**Table {n}. Real-world, Cost_1: method vs. size-matched control (strongest-selector AUC_AFTER_FS).**")
        w("")
        w(_md_table(_test_table_fmt([(REAL[d], f"k={k}", t) for (d, k), t in sorted(res["C_tests"].items())])))
        w("")
        n += 1
        w("### 5.2 Reading the Cost_1 results")
        w("")
        w(_real_text(res))
        w("")
    if res["CL_sum"]:
        w("### 5.3 Legacy cost on real data")
        w("")
        w(f"**Table {n}. Real data: legacy cost vs. Cost_1 for SA, GA and STG (holdout seed means; verdict against 20 size-matched controls).**")
        w("")
        w(_md_table(_real_cost_table(res)))
        w("")
        n += 1
        w(f"**Table {n}. Real-world, legacy cost: method vs. size-matched control (strongest-selector AUC_AFTER_FS).**")
        w("")
        w(_md_table(_test_table_fmt([(REAL[d], f"k={k}", t) for (d, k), t in sorted(res["CL_tests"].items())])))
        w("")
        n += 1
        w(_real_legacy_text(res))
        w("")
    # ------------------------------------------------------------------ 6 (new in 6.0.2)
    if res["G"]:
        n = _gap_section(res, w, rel, plots, n)
    # ------------------------------------------------------------------ 7
    w(_discussion_text(res))
    w("")
    w("## Appendix A. Cost_2 calibration (seed 41, GA 30 x 20 and STG)")
    w("")
    if res["calib"] is not None:
        w(_md_table(_calib_table(res["calib"])))
        w("")
    w("## Appendix B. Reproduction")
    w("")
    w("```")
    w("./run_phase600.sh calib          # lambda_size calibration (seed 41)")
    w("./run_phase600.sh A1             # Part A, Cost_1 (Models 1, 2 x 3 seeds)")
    w("./run_phase600.sh A2 0.5         # Part A, Cost_2, lambda_size = 0.5")
    w("./run_phase600.sh C              # Part C, Cost_1, 3 datasets x k in {10, 20} x 3 seeds")
    w("./.venv/bin/python run_phase_6_0_0_madelon_grid.py --grid core")
    w("./.venv/bin/python run_phase_6_0_0_madelon_grid.py --grid secondary")
    w("./run_phase601.sh L              # 6.0.1: legacy cost, Models 1-3, all methods incl. STG")
    w("./run_phase601.sh M3             # 6.0.1: Model 3 with Cost_1 and Cost_2")
    w("./run_phase601.sh CL             # 6.0.1: real data with the legacy cost")
    w("./run_phase602.sh DP             # 6.0.2: STG-DualProxy, Madelon x 3 costs, PCMAC / BASEHOCK x k x 2 costs")
    w("./run_phase602.sh MC             # 6.0.2: STG-MultiCheck ablation, same cases")
    w("./.venv/bin/python build_report_6_0_2.py")
    w("```")
    w("")
    w("Outputs: `output/phase_6_0_0/` (Phase 6.0.0 runs), `output/phase_6_0_1/` (6.0.1 runs) and `output/phase_6_0_2/` (6.0.2 runs and `report_plots/`).")
    w("")
    w("## Appendix C. Legacy cost: full per-method tables")
    w("")
    for track in TRACKS:
        if (track, "legacy") not in A:
            continue
        w(f"**Table {n}. {TRACKS[track]}, {COSTS['legacy']}: seed means ± std (3 seeds). FS column: seed-averaged winner selector. Hard: test / holdout.**")
        w("")
        w(_md_table(_method_table(A[(track, "legacy")])))
        w("")
        n += 1
    w(f"**Table {n}. Reproduction check: legacy arm of Phase 6.0.1 vs. Report 5 (same evaluator, seeds and random streams; maximum absolute difference over seeds and selectors).**")
    w("")
    w(_md_table(pd.DataFrame({"Track": rp["track"].map(TRACKS), "Method": rp["method"].map(lambda m: METHODS[m][0]),
                              "Max diff N": rp["max_abs_diff_n"].astype(int),
                              "Max diff AUC (holdout)": rp["max_abs_diff_auc"].map(lambda v: f"{v:.1e}")})))
    w("")
    n += 1
    if res["G"]:
        w("## Appendix D. Phase 6.0.2: per-seed results")
        w("")
        w(f"**Table {n}. Per-seed holdout results of the three STG variants (strongest selector; empirical p against the 20 size-matched controls of that seed, minimum 1/21 = 0.048).**")
        w("")
        w(_md_table(_seed_table(res)))
        w("")
    return "\n".join(out) + "\n"


def _real_legacy_text(res: dict) -> str:
    hard = [k for k, s in res["CL_sum"].items() if s.set_index("method").loc["Sample STG", "hard_holdout"]]
    best = min(hard, key=lambda k: _rl(res, k, "Sample STG")["auc_after_fs_holdout_mean"]) if hard else None
    txt = ("**Reading the legacy results.** (1) **STG goes to N = 50 and becomes Hard on holdout** on " +
           ", ".join(f"{REAL[d]} k = {k}" for d, k in sorted(hard)) + ". ")
    if best is not None:
        r, b = _rl(res, best, "Sample STG"), _rl(res, best, "Baseline")
        t = res["CL_tests"][best]
        t = t.loc[(t["optimizer"] == "STG") & (t["split"] == "holdout")].iloc[0]
        txt += (f"The clearest case is {REAL[best[0]]} (k = {best[1]}): $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ {b['auc_all_holdout_mean']:.3f} -> {r['auc_all_holdout_mean']:.3f}, "
                f"$\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ {b['auc_after_fs_holdout_mean']:.3f} -> {r['auc_after_fs_holdout_mean']:.3f}, "
                f"$\\mathrm{{AUC}}_{{\\mathrm{{Pseudo\\_GT}}}}$ {b['auc_gt_all_holdout_mean']:.3f} -> {r['auc_gt_all_holdout_mean']:.3f}, while random 50-sample masks give {t['auc_ctrl']:.3f} (Fisher p = {_fmt_p(t['fisher_p'])}). ")
    txt += ("The Pseudo-GT oracle survives the collapse to N = 50 on real data (at most 0.03 below the Baseline), unlike Model 3, because a few strong words still separate the classes on a small, well-chosen sample. "
            "(2) **GA and SA do not collapse to N = 50 on real data** even with the legacy cost (GA about 120 to 140, SA about 165 to 240): with a 400-sample pool, their budget is too small to remove the remaining samples while staying feasible (GA starts from random masks with about 200 samples; SA is often never feasible on BASEHOCK and RELATHE). They are therefore not Hard, but GA is adversarial in every case. "
            "(3) **RELATHE** stays below the Pseudo-GT floor (0.75 / 0.82) with every cost, so no mask can be Hard there. "
            "(4) **Cost_1 vs. legacy:** Cost_1 keeps 2.5 to 3.5 times more samples with STG and brings $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}}$ to 0.66 to 0.77; the legacy cost gets below 0.70 at the price of N = 50. The size-matched controls show that a large part of the drop is selection in both cases (43 to 71% for STG with the legacy cost).")
    return txt


def _best_real(res: dict) -> tuple:
    """(dataset, k) where STG comes closest to Hard on holdout (smallest max excess)."""
    best, score = None, np.inf
    for key, s in res["C_sum"].items():
        r = s.set_index("method").loc["Sample STG"]
        excess = max(r["auc_all_holdout_mean"], r["auc_after_fs_holdout_mean"]) - THRESHOLD
        if r["auc_gt_all_holdout_mean"] >= 0.85 and excess < score:
            best, score = key, excess
    return best


def _real_summary_sentence(res: dict) -> str:
    key = _best_real(res)
    r, b = _r(res, key, "Sample STG"), _r(res, key, "Baseline")
    n_adv = sum(_verdict(t, "STG") == "adversarial" for t in res["C_tests"].values())
    return (f"STG lowers both $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ and $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ to about 0.66 to 0.77 on holdout "
            f"while $\\mathrm{{AUC}}_{{\\mathrm{{Pseudo\\_GT}}}}$ stays at its Baseline level. The best case is {REAL[key[0]]} (k = {key[1]}): "
            f"$\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ {b['auc_all_holdout_mean']:.3f} -> {r['auc_all_holdout_mean']:.3f}, "
            f"$\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ {b['auc_after_fs_holdout_mean']:.3f} -> {r['auc_after_fs_holdout_mean']:.3f}, "
            f"$\\mathrm{{AUC}}_{{\\mathrm{{Pseudo\\_GT}}}}$ {b['auc_gt_all_holdout_mean']:.3f} -> {r['auc_gt_all_holdout_mean']:.3f}. "
            f"The STG effect is adversarial in {n_adv} of {len(res['C_tests'])} dataset x k cases. No real dataset reaches the full Hard criterion "
            f"on the seed means, but STG comes within about 0.05 of it, and, unlike the Report 1 attempt on RELATHE, the Pseudo-GT signal is never destroyed.")


def _phase_text(core: pd.DataFrame) -> str:
    lo = core.loc[core["class_sep"] <= 1.0]
    hi = core.loc[core["class_sep"] >= 1.4]
    sep_cross = core.groupby("class_sep")["auc_all"].mean()
    first = sep_cross.index[sep_cross >= THRESHOLD].min()
    stg_rate = core["stg_hard_t"].mean()
    ga_rate = core["ga_hard_t"].mean()
    return (
        f"**Reading the diagram.** (1) **FS recovery grows with class_sep.** The Baseline strongest-selector $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ goes from 0.68 to 0.88 at class_sep = 0.8 to 0.94 to 0.99 at class_sep >= 1.6. "
        f"More informative features make FS recovery *harder* at low separation (0.88 for 5 features, 0.68 for 20 features at class_sep = 0.8): the signal per feature is weaker and is spread over more dimensions. "
        f"(2) **Super-features.** From class_sep = {first:.1f}, the depth-3 tree on all 2000 features already reaches $\\mathrm{{AUC}}_{{\\mathrm{{all}}}} \\ge 0.70$ (mean over n_informative). Then the optimizer must break $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ as well as FS, and the success rate drops: "
        f"{lo['any_hard_t'].mean():.0%} (test) / {lo['any_hard_h'].mean():.0%} (holdout) for class_sep <= 1.0, against {hi['any_hard_t'].mean():.0%} / {hi['any_hard_h'].mean():.0%} for class_sep >= 1.4. "
        f"(3) **The sweet spot** for adversarial selection is class_sep in [0.8, 1.0] with 10 to 20 informative features: the Baseline is easy for FS (0.75 to 0.87) and the GT oracle is strong (0.92 to 0.96), but no single feature dominates. "
        f"(4) **STG is the stronger optimizer at this budget**: STG succeeds in {stg_rate:.0%} of all cell-seeds, the short GA (20 x 10, 230 evaluations) in {ga_rate:.0%}. "
        f"Holdout success is always lower than test success, because the search fits the test split (Report 5).")


def _secondary_text(sec: pd.DataFrame) -> str:
    def rate(f, level, col="any_hard_h"):
        s = sec.loc[(sec["factor"] == f) & (sec[f] == level)]
        return s[col].mean()
    return (
        "**One-factor effects (n_informative = 10).** "
        f"**Pool size is the strongest factor.** With 100 pool samples nothing can be hardened (0% success): after the N >= 50 floor there is no room for selection. With 500 pool samples STG hardens 3 of 3 seeds at class_sep = 1.4 and 1.8 *also on holdout*, with holdout $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ of about 0.57 and N of 70 to 115. "
        f"**n_clusters_per_class** changes the geometry most: with 8 clusters per class (and with 4 clusters at class_sep = 1.0) the Baseline GT oracle falls below 0.90 (regime W), and FS recovery falls to 0.60 to 0.70 even without hardening. The dataset is then hard by construction, not by sample selection. "
        f"**n_redundant** raises $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ (more copies of the signal: 0.63 -> 0.77 at class_sep = 1.0), but the hardening success does not fall; with 10 redundant features STG even succeeds more often (redundant features count as FS misses). "
        f"**flip_y** (label noise) helps hardening: success on test rises from {rate('flip_y', 0.0, 'any_hard_t'):.0%} (no noise) to {rate('flip_y', 0.1, 'any_hard_t'):.0%} (10% flipped labels), because noisy samples give the optimizer more ways to break FS. "
        f"**n_features** has a small effect: more noise columns lower $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ (depth-3 trees pick noise more often), so P = 500 has $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ = 0.76 to 0.92 and is harder to harden at low separation.")


def _real_text(res: dict) -> str:
    rel = res["C_sum"].get(("relathe", 20))
    txt = ("**Reading the results.** (1) **STG is the strongest method on every dataset.** It gives the lowest $\\mathrm{AUC}_{\\mathrm{AFTER\\_FS}}$ on holdout in all 6 cases and the lowest $\\mathrm{AUC}_{\\mathrm{all}}$ in 5 of 6 (GA is lower on PCMAC, k = 10), and its effect is much larger than for random subsets of the same size (Delta -0.07 to -0.19). GA is second and also mostly adversarial. SA, as in Part A, stays near the full pool. Random Peeling lowers the AUCs mainly through sample size. "
           "(2) **The Pseudo-GT signal is kept.** $\\mathrm{AUC}_{\\mathrm{Pseudo\\_GT}}$ after STG is within 0.03 of the Baseline in every case. At the same time, the FS selectors find only about 17% of the Pseudo-GT features (Baseline: 70 to 80% on PCMAC and BASEHOCK). STG keeps the samples on which the Pseudo-GT words still separate the classes, and removes the samples that make them *stand out* for a univariate or linear selector. "
           "(3) **Why not fully Hard?** With k = 10 (BASEHOCK, PCMAC) the remaining excess is $\\mathrm{AUC}_{\\mathrm{all}}$ (0.74 to 0.75): a classifier on all words has many redundant, correlated clues, so one removed clue is replaced by another. With k = 20 the excess is FS recovery (0.77 BASEHOCK, 0.72 PCMAC), again through LinearSVC, the selector that the in-loop ANOVA check does not see. ")
    if rel is not None:
        r = rel.set_index("method")
        txt += (f"(4) **RELATHE.** The Pseudo-GT is weak on this dataset ({r.loc['Baseline', 'auc_gt_all_holdout_mean']:.3f} at k = 20 and 0.754 at k = 10, below the 0.85 floor), "
                "so the oracle condition already fails at full N, and the gt_penalty cannot be met by any mask. This agrees with the Report 1 finding that RELATHE has no compact, strong feature set. "
                f"Compared with Report 1, the picture is better: there, SA and GA could only lower $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ to 0.86 to 0.87, and lower values destroyed the empirical GT. Here, STG lowers $\\mathrm{{AUC}}_{{\\mathrm{{all}}}}$ to {r.loc['Sample STG', 'auc_all_holdout_mean']:.3f} and $\\mathrm{{AUC}}_{{\\mathrm{{AFTER\\_FS}}}}$ to {r.loc['Sample STG', 'auc_after_fs_holdout_mean']:.3f}, "
                f"while $\\mathrm{{AUC}}_{{\\mathrm{{Pseudo\\_GT}}}}$ stays at {r.loc['Sample STG', 'auc_gt_all_holdout_mean']:.3f} (Baseline {r.loc['Baseline', 'auc_gt_all_holdout_mean']:.3f}). The signal is no longer destroyed; it was never above 0.85 in the first place. "
                "**Caveats.** The Pseudo-GT is chosen on the full dataset (as specified), so it has seen the holdout samples; the oracle numbers are slightly optimistic. Slashdot is not available locally and was not run.")
    return txt


def _discussion_text(res: dict) -> str:
    return r"""## 7. Theoretical Synthesis, Discussion and Roadmap

### 7.1 What we learned

- **Gradient-based sample selection is the most effective attack so far, under every cost.** STG is adversarial (better than random subsets of the same size, on data the search never saw) in 8 of 9 synthetic track x cost cases and in most real cases, with about 40 true-cost evaluations. SA and GA need 1000 to 2050. The reason is structural: the gradient of the surrogate tells *each* gate how it moves FS recovery and GT recovery at the same time, while SA and GA flip random bits and must find the useful flips by chance.
- **Two sources of hardness, now separated.** The complete cost comparison shows that a hardened dataset can be hard for two reasons: the *number* of samples (any 50-sample subset of a 5000-feature problem is hard for FS) and the *choice* of samples (adversarial selection). The legacy cost uses both and gives the first Hard holdout results (Madelon, BASEHOCK, PCMAC, all with STG at N = 50). The size-neutral costs use only the second; the selection effect is clean (83 to 94% of the drop for STG), but it is not yet strong enough to reach the Hard criterion with 150 to 190 samples.
- **Part of the hardness of Reports 4 and 5 was the N = 50 floor.** The legacy arm reproduces Report 5 exactly, and its SA / GA masks are mostly not different from random masks of the same size on Models 1 and 3. Only STG adds a significant selection effect on top of the size effect on all three models.
- **The in-loop FS proxy was the main weak point of the size-neutral costs, and Phase 6.0.2 closes it in the loop.** Up to 6.0.1 all methods were optimized against ANOVA only. ANOVA becomes blind on the hardened masks, but LinearSVC (and sometimes ExtraTrees importance) still recovered 0.72 to 0.92. With the 3-selector check and the soft L1 branch (Section 6), the STG masks are Hard on test for every selector, the LinearSVC leak on holdout is gone (Madelon $\mathrm{Cost}_2$: 0.822 -> 0.68 to 0.69), and the three selectors now sit close together.
- **The next bottleneck is the search split itself.** The 6.0.2 masks lose about 0.05 AUC from test to holdout, because they are accepted by a hard 0.70 test on the same split they were optimized on. This is now the size of the remaining distance to Hard on Madelon ($\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ 0.73 to 0.77) and on real data ($\mathrm{AUC}_{\mathrm{all}}$ 0.70 to 0.75 with $\mathrm{AUC}_{\mathrm{AFTER\_FS}}$ already at or below 0.70 in several cases).
- **A better gradient helps less than a stricter check.** In the ablation, the 3-selector check alone (MultiCheck) gives most of the gain, and the L1 branch of DualProxy helps in about half of the cases and hurts in the others. With a hard max over the three soft branches only the largest one gets gradient, so the other terms can drift (for example $\mathrm{AUC}_{\mathrm{all}}$ under the legacy cost on real data).
- **The phase diagram explains which datasets can be hardened.** Hardening needs (i) a strong GT oracle, (ii) a weak full-feature classifier ($\mathrm{AUC}_{\mathrm{all}} < 0.70$), and (iii) enough pool samples above the N = 50 floor. Madelon with class_sep <= 1.0 satisfies all three; class_sep >= 1.4 breaks (ii) through super-features; many clusters per class break (i); a small pool breaks (iii). Model 3 breaks (i) as soon as N is small: its 5 GT features need more than 50 samples for a 0.90 oracle on holdout.
- **Link to the hard regime of sparse detection.** As in Report 5, sample selection can push an *easy* instance towards the computationally hard regime (Brennan, Bresler and Huleihel, 2018) only when the planted signal is not too strong. In Madelon terms, class_sep plays the role of the signal strength: above about 1.4 single coordinates carry the signal, and no sub-sample of reasonable size can hide them.

### 7.2 Limitations

- Three seeds per configuration: the minimum Fisher p is 0.006, and single grid cells (3 seeds) are noisy. Verdicts near p = 0.05 are not stable: GA on Madelon with the legacy cost moves from p = 0.036 (Report 5 controls) to 0.056 (Phase 6 controls) only through a different random draw of the controls.
- The STG surrogate (kernel ridge, soft ANOVA, soft L1-SVM) is not ExtraTrees. The true-cost check makes the reported numbers correct, but the gradient can point in a direction that ExtraTrees does not follow. ExtraTrees importance, the strongest selector in several 6.0.2 cases, has no soft branch. The L1 branch uses a truncated (10-step) unrolled gradient around a warm-started solution, which is an approximation of the implicit gradient.
- Phase 6.0.2 changed STG only; SA and GA still use the ANOVA-only check, so the method comparison of Sections 3 and 5 is unchanged and not repeated with the stricter check. Under $\mathrm{Cost}_1$ the first feasible mask is kept (ties at cost 0), which favours masks that sit just under the threshold.
- Real data: the Pseudo-GT is selector-dependent and was chosen on the full data; RELATHE does not satisfy the oracle floor at k = 10 or 20. Part B was run with $\mathrm{Cost}_1$ only.

### 7.3 Roadmap

1. **Stricter acceptance on the search split (new top priority).** Accept a mask only if its true 3-selector cost holds with a margin (for example $\max(\mathrm{AUC}_{\mathrm{all}}, \mathrm{AUC}_{\mathrm{AFTER\_FS}}) \le 0.65$ on test), and break the $\mathrm{Cost}_1$ ties by the lowest hardness value instead of the first feasible mask. Alternatively, train the gates on one half of the test split and accept masks on the other half (hold-in split). Section 6.4 shows that the remaining gap to Hard is about the size of the test-to-holdout gap, so this is the most direct step.
2. **Smooth maximum over the surrogate branches.** Replace the hard max over $\mathrm{sAUC}_{\mathrm{all}}$, $\mathrm{sAUC}_{\mathrm{FS}}$ and $\mathrm{sAUC}_{\mathrm{L1}}$ by a log-sum-exp, so all branches get gradient, and add a soft proxy for the ExtraTrees-importance selector (for example a gradient-boosted stump surrogate or a random-feature kernel).
3. **An intermediate size floor.** The legacy cost always ends at N = 50, and the stricter check can also push $\mathrm{Cost}_1$ to the floor (PCMAC k = 20 MultiCheck). A floor of N >= 100 would make the N >= 100 target a constraint instead of a hope.
4. **The 3-selector check for SA and GA** (on a cached subset of candidates), so that all optimizers are compared under the same in-loop proxy.
5. **Hybrid STG + GA.** Seed the GA population with STG masks (different thresholds and seeds), then polish with the true cost.
6. **Larger pools.** Part B shows that a 500-sample pool makes hardening transfer to holdout; a larger pool also lowers the selection bias of item 1. Repeat Parts A and 6 with pool = 500.
7. **Real data.** Choose the Pseudo-GT on the pool only (no holdout leakage); add k = 50 for RELATHE so that the oracle floor can hold; add Slashdot once a local copy is available."""


def main() -> None:
    args = _parse_args()
    md_path, docx_path = Path(args.markdown_output).resolve(), Path(args.docx_output).resolve()
    plots = ensure_dir(PHASE602 / "report_plots")
    res = compute()
    _print_tables(res)
    _plot_partA(res["A"], plots / "partA_holdout_controls.png")
    _plot_cost_n(res["cost_rows"], plots / "cost_vs_n.png")
    if res["stg_hist"] is not None:
        _plot_stg_curve(res["stg_hist"], "Sample STG training, Model 2 (Madelon), Cost_1, seed 42",
                        plots / "stg_training_curve.png")
    if "grid_core" in res:
        _plot_phase(res["grid_core"], plots / "madelon_phase_diagram.png")
    if "grid_secondary" in res:
        _plot_secondary(res["grid_secondary"], plots / "madelon_secondary_sweeps.png")
    if res["C"]:
        _plot_real(res["C"], plots / "realworld_holdout.png")
    if res["G"]:
        _plot_gap(res, plots / "proxy_gap_holdout.png")
    if res["dp_hist"] is not None:
        _plot_dp_curve(res["dp_hist"], plots / "dualproxy_training_curve.png")
    markdown = _markdown(res, md_path.parent, plots.resolve())
    # The DOCX renderer has no italics: drop single-asterisk emphasis so no literal "*" shows in Word.
    markdown = re.sub(r"(?<![*\w])\*(?!\*)([^*\n$]+?)(?<!\*)\*(?![*\w])", r"\1", markdown)
    md_path.write_text(markdown, encoding="utf-8")
    _render_docx(markdown, md_path.parent, docx_path)
    print(f"\nWrote {md_path}\nWrote {docx_path}")


if __name__ == "__main__":
    main()
