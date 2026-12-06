#!/usr/bin/env python3
"""Build Report 5.0.0 from run_phase_5_0_0_benchmark.py outputs.

Reads the latest run directory of each track under --phase-root (model1/, model2/, model3/,
model3_unsigned_ablation/), builds the seed-averaged summary tables, the size-matched control
test, and the figures, prints the tables to stdout, and writes the report as Markdown and DOCX.
The DOCX is rendered from the same Markdown source, so the two files cannot drift apart.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from build_snr_madelon_report import Document, Inches, Pt, RGBColor, WD_ALIGN_PARAGRAPH, BLUE, _resolve_run_dir
from src.hardening import LABEL_SIZE, LEGEND_SIZE, TICK_SIZE, TITLE_SIZE
from src.omml import add_math
from src.utils import ensure_dir

THRESHOLD = 0.70
MIN_GT_AUC = 0.90
RESULTS_FILE = "phase_5_0_0_results_per_seed.csv"
MODELS = ("model1", "model2", "model3")
MODEL_TITLES = {
    "model1": "Model 1 (Spiked Covariance)",
    "model2": "Model 2 (Madelon)",
    "model3": "Model 3 (Sparse Linear, signed beta)",
}
# Raw method name -> (table label, color, hatch). Controls reuse their optimizer's color, hatched.
METHODS = {
    "Baseline": ("Baseline (Full N)", "tab:green", ""),
    "Random Peeling": ("Random Peeling", "tab:purple", ""),
    "Simulated Annealing": ("Simulated Annealing (SA)", "tab:orange", ""),
    "SA Control": ("SA Control (Random N_SA)", "tab:orange", "//"),
    "Genetic Algorithm": ("Genetic Algorithm (GA)", "tab:blue", ""),
    "GA Control": ("GA Control (Random N_GA)", "tab:blue", "//"),
}
OPTIMIZER_CONTROL = (("Simulated Annealing", "SA Control", "SA"), ("Genetic Algorithm", "GA Control", "GA"))
SPLITS = (("test", ""), ("holdout", "_holdout"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Report 5.0.0.")
    parser.add_argument("--phase-root", default="output/phase_5_0_0")
    parser.add_argument("--markdown-output", default="reports/generating_hard_dataset_report_5_0_0.md")
    parser.add_argument("--docx-output", default="reports/generating_hard_dataset_report_5_0_0.docx")
    return parser.parse_args()


# ----------------------------------------------------------------------------- data


def _load(phase_root: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Path], pd.DataFrame | None]:
    frames, run_dirs = {}, {}
    for model in MODELS:
        run_dir = _resolve_run_dir(phase_root / model, RESULTS_FILE)
        run_dirs[model] = run_dir
        frames[model] = pd.read_csv(run_dir / RESULTS_FILE)
    ablation = None
    ablation_root = phase_root / "model3_unsigned_ablation"
    if ablation_root.exists():
        run_dirs["model3_unsigned"] = _resolve_run_dir(ablation_root, RESULTS_FILE)
        ablation = pd.read_csv(run_dirs["model3_unsigned"] / RESULTS_FILE)
    return frames, run_dirs, ablation


def _collapse_controls(df: pd.DataFrame) -> pd.DataFrame:
    """Average control replicates to one row per (method, seed, selector) so every method
    contributes exactly one value per seed to the across-seed mean +/- std."""
    keys = ["method", "seed", "fs_selector"]
    numeric = df.select_dtypes("number").columns.difference(["seed", "control_rep"])
    return df.groupby(keys, as_index=False)[list(numeric)].mean()


def _summarize(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Seed-averaged-winner protocol (Reports 4.x): the reported selector per method is the one
    with the highest seed-averaged AUC_AFTER_FS on this split (the strongest FS attacker)."""
    df = _collapse_controls(df)
    shared_cols = ["dataset_size_n", f"auc_all{suffix}", f"auc_gt_all{suffix}", "minority_ratio"]
    fs_cols = [f"auc_after_fs{suffix}", "recall_fs", "f1_fs"]
    shared = df.groupby(["method", "seed"])[shared_cols].first().groupby("method").agg(["mean", "std"])
    shared.columns = [f"{c}_{s}" for c, s in shared.columns]
    per_sel = df.groupby(["method", "fs_selector"])[fs_cols].agg(["mean", "std"])
    per_sel.columns = [f"{c}_{s}" for c, s in per_sel.columns]
    per_sel = per_sel.reset_index()
    winners = per_sel.loc[per_sel.groupby("method")[f"auc_after_fs{suffix}_mean"].idxmax()]
    summary = winners.merge(shared.reset_index(), on="method")
    summary = summary.rename(columns=lambda c: c.replace(suffix, "") if suffix else c)
    summary["hard"] = (
        (summary["auc_all_mean"] <= THRESHOLD)
        & (summary["auc_after_fs_mean"] <= THRESHOLD)
        & (summary["auc_gt_all_mean"] >= MIN_GT_AUC)
    )
    order = {m: i for i, m in enumerate(METHODS)}
    return summary.sort_values("method", key=lambda s: s.map(order)).reset_index(drop=True)


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return "n/a"
    return f"{mean:.{digits}f}" if pd.isna(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def _results_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        label = METHODS[r["method"]][0]
        rows.append({
            "Method": f"**{label}**" if r["method"] == "Baseline" else label,
            "N (Sample Size)": _fmt(r["dataset_size_n_mean"], r["dataset_size_n_std"], 1),
            "AUC_all": _fmt(r["auc_all_mean"], r["auc_all_std"]),
            "AUC_gt": _fmt(r["auc_gt_all_mean"], r["auc_gt_all_std"]),
            "Best FS_Selector": r["fs_selector"],
            "AUC_AFTER_FS": _fmt(r["auc_after_fs_mean"], r["auc_after_fs_std"]),
            "Recall_FS": _fmt(r["recall_fs_mean"], r["recall_fs_std"]),
            "Hard (seed-avg)": "Yes" if r["hard"] else "No",
        })
    return pd.DataFrame(rows)


def _strongest_attacker(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Per (method, seed, control_rep): AUC_AFTER_FS of the strongest of the 3 FS selectors."""
    df = df.copy()
    df["control_rep"] = df["control_rep"].fillna(-1) if "control_rep" in df else -1
    return df.groupby(["method", "seed", "control_rep"], as_index=False)[f"auc_after_fs{suffix}"].max().rename(
        columns={f"auc_after_fs{suffix}": "auc"}
    )


def _adversarial_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Optimizer vs. its size-matched control, per split.

    Statistic: per-seed AUC_AFTER_FS of the strongest selector (max over ANOVA/ExtraTrees/LinearSVC).
    Per seed: one-sided empirical p = (1 + #{control <= optimizer}) / (R + 1). Across seeds:
    Fisher's combined p, and a one-sided paired t-test of optimizer vs. control mean.
    """
    rows = []
    for split, suffix in SPLITS:
        best = _strongest_attacker(df, suffix)
        for opt, ctrl, short in OPTIMIZER_CONTROL:
            o = best.loc[best["method"] == opt].set_index("seed")["auc"]
            c = best.loc[best["method"] == ctrl]
            if o.empty or c.empty:
                continue
            per_seed_p, deltas, zs, ctrl_means = [], [], [], []
            for seed, opt_auc in o.items():
                ctrl_auc = c.loc[c["seed"] == seed, "auc"].to_numpy()
                per_seed_p.append((1 + np.sum(ctrl_auc <= opt_auc)) / (ctrl_auc.size + 1))
                ctrl_means.append(ctrl_auc.mean())
                deltas.append(opt_auc - ctrl_auc.mean())
                zs.append((opt_auc - ctrl_auc.mean()) / ctrl_auc.std(ddof=1) if ctrl_auc.size > 1 else np.nan)
            fisher_p = stats.combine_pvalues(per_seed_p, method="fisher").pvalue
            t_p = (
                stats.ttest_rel(o.to_numpy(), ctrl_means, alternative="less").pvalue if len(deltas) > 1 else np.nan
            )
            rows.append({
                "split": split,
                "optimizer": short,
                "auc_opt": float(o.mean()),
                "auc_ctrl": float(np.mean(ctrl_means)),
                "delta": float(np.mean(deltas)),
                "delta_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else np.nan,
                "z_mean": float(np.nanmean(zs)),
                "per_seed_p": per_seed_p,
                "fisher_p": float(fisher_p),
                "paired_t_p": float(t_p),
                "n_seeds": len(deltas),
                "n_controls": int(c.groupby("seed").size().iloc[0]),
            })
    return pd.DataFrame(rows)


def _decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Split the Baseline -> optimizer AUC_AFTER_FS drop (strongest selector, seed mean) into
    size effect (Baseline -> size-matched control) + selection effect (control -> optimizer)."""
    rows = []
    for split, suffix in SPLITS:
        best = _strongest_attacker(df, suffix)
        per_method = best.groupby(["method", "seed"])["auc"].mean().groupby("method").mean()
        base = per_method["Baseline"]
        for opt, ctrl, short in OPTIMIZER_CONTROL:
            if opt not in per_method or ctrl not in per_method:
                continue
            total, size_eff, sel_eff = base - per_method[opt], base - per_method[ctrl], per_method[ctrl] - per_method[opt]
            rows.append({
                "split": split, "optimizer": short, "base": base, "ctrl": per_method[ctrl], "opt": per_method[opt],
                "total": total, "size_effect": size_eff, "selection_effect": sel_eff,
                "selection_share": sel_eff / total if total > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def _decomposition_table(dec: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "Optimizer": r["optimizer"],
        "Split": r["split"],
        "Baseline": f"{r['base']:.3f}",
        "Control": f"{r['ctrl']:.3f}",
        "Optimizer AUC": f"{r['opt']:.3f}",
        "Total drop": f"{r['total']:+.3f}",
        "Size effect": f"{r['size_effect']:+.3f}",
        "Selection effect": f"{r['selection_effect']:+.3f}",
        "Selection share": "n/a" if pd.isna(r["selection_share"]) else f"{100 * r['selection_share']:.0f}%",
    } for _, r in dec.iterrows()])


def _per_seed_table(df: pd.DataFrame, tests: pd.DataFrame, opt: str = "Genetic Algorithm", ctrl: str = "GA Control") -> pd.DataFrame:
    """Report 4 Table 4 convention: per-seed detail for GA, now with its matched control."""
    best_t = _strongest_attacker(df, "")
    best_h = _strongest_attacker(df, "_holdout")
    p_test = tests.loc[(tests["split"] == "test") & (tests["optimizer"] == "GA"), "per_seed_p"]
    p_hold = tests.loc[(tests["split"] == "holdout") & (tests["optimizer"] == "GA"), "per_seed_p"]
    rows = []
    for i, seed in enumerate(sorted(df["seed"].unique())):
        base = df.loc[(df["method"] == "Baseline") & (df["seed"] == seed)].iloc[0]
        o = df.loc[(df["method"] == opt) & (df["seed"] == seed)]
        o_rows = o.iloc[0]
        sel = lambda b, m: b.loc[(b["method"] == m) & (b["seed"] == seed), "auc"]  # noqa: E731
        rows.append({
            "Seed": str(seed),
            "Baseline AUC_all": f"{base['auc_all']:.3f}",
            "GA N": str(int(o_rows["dataset_size_n"])),
            "GA AUC_all": f"{o_rows['auc_all']:.3f}",
            "GA AUC_gt": f"{o_rows['auc_gt_all']:.3f}",
            "GA AUC_AFTER_FS (test)": f"{sel(best_t, opt).iloc[0]:.3f}",
            "Control AUC_AFTER_FS (test)": f"{sel(best_t, ctrl).mean():.3f}",
            "p (test)": _fmt_p(p_test.iloc[0][i]) if len(p_test) else "n/a",
            "GA AUC_AFTER_FS (holdout)": f"{sel(best_h, opt).iloc[0]:.3f}",
            "Control AUC_AFTER_FS (holdout)": f"{sel(best_h, ctrl).mean():.3f}",
            "p (holdout)": _fmt_p(p_hold.iloc[0][i]) if len(p_hold) else "n/a",
            "GA Recall_FS (max)": f"{o['recall_fs'].max():.2f}",
        })
    return pd.DataFrame(rows)


def _control_feasibility(df: pd.DataFrame) -> pd.DataFrame:
    """Fraction of control masks the in-loop cost function marks feasible, vs. the optimizer."""
    rows = []
    for opt, ctrl, short in OPTIMIZER_CONTROL:
        o = df.loc[df["method"] == opt].groupby("seed").first()
        c = df.loc[df["method"] == ctrl].groupby(["seed", "control_rep"]).first()
        if o.empty or c.empty:
            continue
        rows.append({
            "optimizer": short,
            "opt_feasible_seeds": int(o["optimizer_feasible"].astype(bool).sum()),
            "n_seeds": int(len(o)),
            "ctrl_feasible_frac": float(c["optimizer_feasible"].astype(bool).mean()),
            "opt_inloop": float(np.maximum(o["inloop_auc_all"], o["inloop_auc_after_fs"]).mean()),
            "ctrl_inloop": float(np.maximum(c["inloop_auc_all"], c["inloop_auc_after_fs"]).mean()),
        })
    return pd.DataFrame(rows)


def _fmt_p(p: float) -> str:
    if pd.isna(p):
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def _adversarial_table(tests: pd.DataFrame, feas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, t in tests.iterrows():
        f = feas.loc[feas["optimizer"] == t["optimizer"]].iloc[0]
        rows.append({
            "Optimizer vs. control": f"{t['optimizer']} vs. {t['optimizer']} Control",
            "Split": t["split"],
            "AUC_AFTER_FS opt": f"{t['auc_opt']:.3f}",
            "AUC_AFTER_FS ctrl": f"{t['auc_ctrl']:.3f}",
            "Delta (opt - ctrl)": _fmt(t["delta"], t["delta_std"]),
            "Mean z": f"{t['z_mean']:.2f}",
            "Per-seed p": ", ".join(_fmt_p(p) for p in t["per_seed_p"]),
            "Fisher p": _fmt_p(t["fisher_p"]),
            "Paired t p": _fmt_p(t["paired_t_p"]),
            "Ctrl feasible (in-loop)": f"{100 * f['ctrl_feasible_frac']:.0f}%",
        })
    return pd.DataFrame(rows)


def _sign_table(signed: pd.DataFrame, unsigned: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, df in ((r"Unsigned ($\beta^*_j = +1$)", unsigned), (r"Signed ($\beta^*_j \in \{-1, +1\}$)", signed)):
        base = df.loc[df["method"] == "Baseline"]
        shared = base.groupby("seed")[["auc_all", "auc_gt_all"]].first()
        row = {
            "Model 3 baseline": label,
            "AUC_all": _fmt(shared["auc_all"].mean(), shared["auc_all"].std()),
            "AUC_gt": _fmt(shared["auc_gt_all"].mean(), shared["auc_gt_all"].std()),
        }
        for sel in ("ANOVA", "ExtraTrees", "LinearSVC"):
            s = base.loc[base["fs_selector"] == sel]
            row[f"Recall {sel}"] = _fmt(s["recall_fs"].mean(), s["recall_fs"].std())
            row[f"AUC_AFTER_FS {sel}"] = _fmt(s["auc_after_fs"].mean(), s["auc_after_fs"].std())
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- plots


def _plot_model(summary: pd.DataFrame, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    specs = (
        ("dataset_size_n", "Sample size N", False),
        ("auc_all", "AUC_all (all P features)", True),
        ("auc_after_fs", "AUC_AFTER_FS (strongest selector)", True),
        ("auc_gt_all", "AUC_gt (oracle GT features)", True),
    )
    x = np.arange(len(summary))
    labels = [METHODS[m][0].replace(" (", "\n(") for m in summary["method"]]
    for ax, (col, sub_title, auc_like) in zip(axes, specs):
        vals = summary[f"{col}_mean"].to_numpy(float)
        errs = summary[f"{col}_std"].fillna(0).to_numpy(float)
        for xi, v, e, m in zip(x, vals, errs, summary["method"]):
            _, color, hatch = METHODS[m]
            ax.bar(xi, v, yerr=e, color=color, alpha=0.85 if not hatch else 0.35, hatch=hatch,
                   edgecolor=color, capsize=4)
            ax.text(xi, v + e + (0.01 if auc_like else 2), f"{v:.3f}" if auc_like else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=LEGEND_SIZE - 1)
        if auc_like:
            ax.set_ylim(0.0, 1.1)
            ax.axhline(MIN_GT_AUC if col == "auc_gt_all" else THRESHOLD, color="red", ls="--", lw=1.5, alpha=0.7)
        else:
            ax.axhline(50, color="gray", ls=":", lw=1.5, alpha=0.7)
        ax.set_title(sub_title, fontsize=TITLE_SIZE - 2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=TICK_SIZE - 2)
        ax.tick_params(axis="y", labelsize=TICK_SIZE)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(f"{title}: seed-averaged results (mean ± std, 3 seeds; test split)",
                 fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_adversarial(frames: dict[str, pd.DataFrame], path: Path) -> None:
    """Per model (column) and optimizer (row): control-mask distribution vs. the optimizer mask,
    per seed, on the test split (seen by the search) and the independent holdout split."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 10), sharey=True)
    for col, model in enumerate(MODELS):
        for row, (opt, ctrl, short) in enumerate(OPTIMIZER_CONTROL):
            ax = axes[row, col]
            color = METHODS[opt][1]
            seeds = sorted(frames[model]["seed"].unique())
            for split_idx, (split, suffix) in enumerate(SPLITS):
                best = _strongest_attacker(frames[model], suffix)
                for s_idx, seed in enumerate(seeds):
                    xpos = s_idx * 3 + split_idx
                    c = best.loc[(best["method"] == ctrl) & (best["seed"] == seed), "auc"].to_numpy()
                    o = best.loc[(best["method"] == opt) & (best["seed"] == seed), "auc"].to_numpy()
                    jitter = np.random.default_rng(seed).uniform(-0.18, 0.18, c.size)
                    ax.scatter(xpos + jitter, c, s=22, color="gray", alpha=0.55,
                               label="Size-matched random control" if (s_idx, split_idx) == (0, 0) else None)
                    ax.scatter([xpos], o, s=200, marker="*" if split == "test" else "P", color=color,
                               edgecolor="black", zorder=5,
                               label=f"{short} mask ({split})" if s_idx == 0 else None)
            ax.axhline(THRESHOLD, color="red", ls="--", lw=1.5, alpha=0.7)
            ax.set_xticks([s * 3 + 0.5 for s in range(len(seeds))])
            ax.set_xticklabels([f"seed {s}\n(test | holdout)" for s in seeds], fontsize=TICK_SIZE - 1)
            ax.set_title(f"{MODEL_TITLES[model]}: {short}", fontsize=TITLE_SIZE - 3, fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(axis="y", labelsize=TICK_SIZE)
            if col == 0:
                ax.set_ylabel("AUC_AFTER_FS (strongest selector)", fontsize=LABEL_SIZE)
            ax.legend(fontsize=LEGEND_SIZE - 2, loc="best", framealpha=0.85)
    fig.suptitle("Adversarial proof: optimizer mask vs. size- and balance-matched random masks",
                 fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- markdown -> docx


def _md_table(df: pd.DataFrame) -> str:
    def cell(value) -> str:
        return str(value).replace("|", "\\|")  # a literal pipe (e.g. |GT|) must not split the row

    lines = ["| " + " | ".join(cell(c) for c in df.columns) + " |", "| " + " | ".join(":---" for _ in df.columns) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _add_runs(paragraph, text: str, size: float = 10, bold: bool = False) -> None:
    """Render $math$ (as native OMML), **bold** and `code` inline markup as docx runs."""
    for token in re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|`[^`]+`)", text):
        if not token:
            continue
        if token.startswith("$"):
            add_math(paragraph, token[1:-1])
            continue
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
        else:
            run = paragraph.add_run(token)
            run.bold = bold or None
        run.font.size = Pt(size)


def _split_table_row(line: str) -> list[str]:
    """Split a markdown table row on unescaped pipes; '\\|' stays a literal pipe."""
    cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [c.strip().replace("\\|", "|") for c in cells]


def _render_docx(markdown: str, md_dir: Path, docx_path: Path) -> None:
    if Document is None:
        raise ImportError("python-docx is required to build the DOCX report.")
    document = Document()
    document.styles["Normal"].font.name = "Calibri"
    document.styles["Normal"].font.size = Pt(10)
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            block = []
            i += 1
            while not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            p = document.add_paragraph()
            run = p.add_run("\n".join(block))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif line.startswith("$$"):
            add_math(document.add_paragraph(), line.strip().strip("$"), display=True)
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            heading = document.add_heading(line.lstrip("#").strip(), level=0 if level == 1 else level - 1)
            for run in heading.runs:
                run.font.color.rgb = RGBColor(*BLUE)
            if level == 1:
                heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(_split_table_row(lines[i]))
                i += 1
            i -= 1
            header, body = block[0], block[2:]
            if any(len(row) != len(header) for row in body):
                raise ValueError(f"Table row width does not match header {header}")
            table = document.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            for j, cell in enumerate(header):
                table.rows[0].cells[j].text = ""
                _add_runs(table.rows[0].cells[j].paragraphs[0], cell, 8, bold=True)
            for body_row in body:
                cells = table.add_row().cells
                for j, cell in enumerate(body_row):
                    _add_runs(cells[j].paragraphs[0], cell, 8)
        elif line.startswith("!["):
            caption, rel = re.match(r"!\[(.*)\]\((.*)\)", line).groups()
            document.add_picture(str((md_dir / rel).resolve()), width=Inches(6.8))
            cap = document.add_paragraph()
            _add_runs(cap, caption, 9)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("- "):
            _add_runs(document.add_paragraph(style="List Bullet"), line[2:])
        elif line.strip():
            block = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"[#|!`$-]", lines[i + 1]):
                i += 1
                block.append(lines[i])
            _add_runs(document.add_paragraph(), " ".join(block))
        i += 1
    document.save(str(docx_path))


# ----------------------------------------------------------------------------- narrative


def _rel(path: Path, base: Path) -> str:
    import os

    return os.path.relpath(path, base)


SHORT = {"model1": "Model 1", "model2": "Model 2", "model3": "Model 3"}
# LaTeX names for the metrics, used inside $...$ (rendered as OMML in the DOCX).
AUC_ALL = r"\mathrm{AUC}_{\mathrm{all}}"
AUC_GT = r"\mathrm{AUC}_{\mathrm{gt}}"
AUC_FS = r"\mathrm{AUC}_{\mathrm{AFTER\_FS}}"
BETA_J = r"\beta^*_j"


def _row(summary: pd.DataFrame, method: str) -> pd.Series:
    return summary.set_index("method").loc[method]


def _test(m: dict, split: str, opt: str) -> pd.Series:
    t = m["tests"]
    return t.loc[(t["split"] == split) & (t["optimizer"] == opt)].iloc[0]


def _dec(m: dict, split: str, opt: str) -> pd.Series:
    d = m["dec"]
    return d.loc[(d["split"] == split) & (d["optimizer"] == opt)].iloc[0]


def _verdict(m: dict, opt: str) -> str:
    """adversarial: significant on the unseen holdout; test-only: significant only on the split
    the search saw; size: no significant difference from the size-matched control."""
    test, hold = _test(m, "test", opt), _test(m, "holdout", opt)
    if hold["delta"] < 0 and hold["fisher_p"] < 0.05:
        return "adversarial"
    if test["delta"] < 0 and test["fisher_p"] < 0.05:
        return "test-only"
    return "size"


VERDICT_TEXT = {
    "adversarial": "true adversarial selection (significant on the unseen holdout split)",
    "test-only": "selection that fits the search split only (significant on test, not on holdout)",
    "size": "sample-size degradation (no significant difference from the size-matched control)",
}


def _hard_methods(summary: pd.DataFrame, controls: bool) -> list[str]:
    names = [m for m in summary.loc[summary["hard"], "method"] if m != "Baseline"]
    return [METHODS[m][0] for m in names if ("Control" in m) == controls]


def _holdout_hard_paragraph(ctx: dict) -> str:
    """Does the Hard criterion of the GA mask transfer to the holdout split? Names the failed condition."""
    parts = []
    n_hard_hold = 0
    for model in MODELS:
        hold = ctx[model]["summary_holdout"]
        n_hard_hold += len(_hard_methods(hold, controls=False))
        g = _row(hold, "Genetic Algorithm")
        failed = []
        if g["auc_all_mean"] > THRESHOLD:
            failed.append(f"${AUC_ALL} = {g['auc_all_mean']:.3f} > {THRESHOLD:.2f}$")
        if g["auc_after_fs_mean"] > THRESHOLD:
            failed.append(f"${AUC_FS} = {g['auc_after_fs_mean']:.3f} > {THRESHOLD:.2f}$")
        if g["auc_gt_all_mean"] < MIN_GT_AUC:
            failed.append(f"${AUC_GT} = {g['auc_gt_all_mean']:.3f} < {MIN_GT_AUC:.2f}$")
        parts.append(f"{SHORT[model]}: " + ("satisfied" if not failed else ", ".join(failed)))
    lead = ("**Transfer to the holdout split.** "
            + ("No hardening method satisfies the full Hard criterion on the holdout split. " if n_hard_hold == 0 else
               f"{n_hard_hold} method-model pairs satisfy the full Hard criterion on the holdout split. "))
    return (lead + "The GA mask on holdout: " + "; ".join(parts) + ". The search enforces all constraints on "
            "the test split only, including the $\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.90$ floor. Thus the margins on the test split are "
            "partly fitted to that split, and the dataset is only marginally Hard on new data.")


def _theory_numbers(n_values: tuple[int, ...] = (200, 50)) -> pd.DataFrame:
    """Sparse PCA spike-strength scales (constants omitted) for k=5, d=p=5000.

    Statistical: theta* = sqrt(k log d / n) (Berthet & Rigollet 2013, Cor. 4). Poly-time (SDP, the
    planted-clique-tight barrier up to logs): sqrt(k^2 log d / n) (B&R Thm. 5 / Cor. 9). Sum test,
    which needs a biased spike: sqrt(n) / k (Brennan, Bresler & Huleihel 2018, App. A.2).
    """
    k, p = 5, 5000
    rows = []
    for n in n_values:
        rows.append({
            "N": str(n),
            r"$k / \sqrt{N}$": f"{k / np.sqrt(n):.2f}",
            r"Statistical $\sqrt{k \log p / N}$": f"{np.sqrt(k * np.log(p) / n):.2f}",
            r"Poly-time (SDP) $\sqrt{k^2 \log p / N}$": f"{np.sqrt(k ** 2 * np.log(p) / n):.2f}",
            r"Sum test $\sqrt{N} / k$ (biased spike only)": f"{np.sqrt(n) / k:.2f}",
        })
    return pd.DataFrame(rows)


def _build_markdown(ctx: dict, md_dir: Path) -> str:  # noqa: C901 - linear report template
    cfg = ctx["config"]
    c1 = cfg["model1"]
    m1, m2, m3 = ctx["model1"], ctx["model2"], ctx["model3"]
    n_ctrl = int(c1["n_controls"])
    budget = f"SA = {c1['sa_iters']} iterations, GA = {c1['ga_pop_size']} x {c1['ga_generations']} (population x generations)"
    tables = iter(range(1, 100))
    figures = iter(range(1, 100))
    out: list[str] = []
    add = out.append

    def table(df: pd.DataFrame, caption: str) -> None:
        add(f"**Table {next(tables)}. {caption}**")
        add("")
        add(_md_table(df))
        add("")

    def figure(path: Path, caption: str) -> None:
        add(f"![Figure {next(figures)}. {caption}]({_rel(path, md_dir)})")
        add("")

    verdicts = {model: {opt: _verdict(ctx[model], opt) for opt in ("SA", "GA")} for model in MODELS}
    ga_adv = [SHORT[m] for m in MODELS if verdicts[m]["GA"] == "adversarial"]
    ga_size = [SHORT[m] for m in MODELS if verdicts[m]["GA"] == "size"]

    # ------------------------------------------------------------------ title
    add("# Report 5: Dataset Hardening Benchmark")
    add("")
    add("Phase 5.0.0: size-matched random controls, STG-style signed coefficients, per-seed dataset "
        "regeneration, and the full search budget on all three models.")
    add("")

    # ------------------------------------------------------------------ 1
    add("## 1. Executive Summary and Supervisor Feedback Integration")
    add("")
    add("### 1.1 What changed from Report 4")
    add("")
    add("- **Size-matched random control (Dan).** For each SA or GA sample mask with N_opt samples, we draw "
        f"{n_ctrl} random masks with exactly N_opt samples. Each random mask also keeps the same number of "
        "samples per class as the optimizer mask. We score each mask with the same full evaluation.")
    add(f"- **STG-style signed coefficients for Model 3 (Ofir).** Each active coefficient ${BETA_J}$ is drawn "
        r"uniformly from $\{-1, +1\}$ (Yamada et al., 2020). "
        f"Report 4 used ${BETA_J} = +1$ for all active features.")
    add("- **Per-seed dataset regeneration.** For each seed s in {42, 43, 44}, each model generates a new "
        "dataset with random_state = s. Report 4 regenerated only the Madelon dataset per seed.")
    add("- **Independent holdout split.** SA and GA score each candidate mask on the test split. Thus a low "
        "test AUC can also come from a mask that fits that test split. We add a third split (holdout) that "
        "the search never sees, and we score every method on it.")
    add(f"- **Full search budget on all models.** {budget}. Report 4 used SA = 150 and GA = 20 x 15 for "
        "Models 1 and 3.")
    add("- **Larger pool for Models 1 and 3.** The pool is now 200 samples (Report 4: 100). This gives the "
        "optimizer room below the full pool before it reaches the N >= 50 floor.")
    add("- **Unchanged.** The cost function, the constraints (min_dataset_size = 50, min_minority_ratio = "
        "0.40, $\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.90$, hardness threshold 0.70), the FS selectors, and the seed-averaged winner rule "
        "are the same as in Report 4.")
    add("")
    add("### 1.2 Key results")
    add("")
    for model in MODELS:
        m = ctx[model]
        s = m["summary"]
        hard = _hard_methods(s, controls=False)
        hard_ctrl = _hard_methods(s, controls=True)
        ga = _row(s, "Genetic Algorithm")
        tg, hg, dg = _test(m, "test", "GA"), _test(m, "holdout", "GA"), _dec(m, "holdout", "GA")
        line = (
            f"- **{MODEL_TITLES[model]}.** Methods that satisfy the full Hard criterion: "
            f"{', '.join(hard) if hard else 'none'}"
            f"{'; size-matched controls that also satisfy it: ' + ', '.join(hard_ctrl) if hard_ctrl else ''}. "
            f"GA keeps N = {ga['dataset_size_n_mean']:.0f} samples. Strongest-selector AUC_AFTER_FS: GA "
            f"{tg['auc_opt']:.3f} vs. its control {tg['auc_ctrl']:.3f} on test (Fisher p = {_fmt_p(tg['fisher_p'])}), "
            f"and {hg['auc_opt']:.3f} vs. {hg['auc_ctrl']:.3f} on holdout (Fisher p = {_fmt_p(hg['fisher_p'])}). "
        )
        if dg["total"] > 0 and not pd.isna(dg["selection_share"]):
            line += (f"On holdout, sample selection causes {100 * max(dg['selection_share'], 0):.0f}% of the drop from "
                     f"Baseline, and sample size causes the remainder. ")
        line += f"Verdict for GA: {VERDICT_TEXT[verdicts[model]['GA']]}."
        add(line)
    add("")
    add("**Answer to the control-group question.** "
        + (f"The GA collapse in AUC_AFTER_FS is true adversarial selection for {', '.join(ga_adv)}: GA is "
           "significantly harder than random subsets of the same size and class balance, also on data that "
           "the search never saw. " if ga_adv else
           "No model shows a GA advantage over its size-matched control that is significant on the unseen "
           "holdout split. ")
        + (f"For {', '.join(ga_size)}, the collapse is mainly a sample-size effect: random subsets of the "
           "same size are almost as hard as the GA subset. " if ga_size else "")
        + ("In these models, the optimizer still keeps more GT signal (higher AUC_gt) than the random "
           "controls (Section 4.5). " if ga_size else "")
        + "Section 4 gives the full statistical analysis.")
    add("")
    add(_holdout_hard_paragraph(ctx))
    add("")
    low_gt = [
        f"{SHORT[m]} (AUC_gt = {_fmt(_row(ctx[m]['summary'], 'Baseline')['auc_gt_all_mean'], _row(ctx[m]['summary'], 'Baseline')['auc_gt_all_std'])})"
        for m in MODELS if _row(ctx[m]["summary"], "Baseline")["auc_gt_all_mean"] < MIN_GT_AUC
    ]
    if low_gt:
        add("**Calibration note.** At full N, the Baseline of " + ", ".join(low_gt) + " is below the 0.90 "
            "target. Thus local SNR = 3.0 does not fully satisfy the $\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.90$ condition for this model. "
            "Report 4 showed the same result (0.887). The hardened subsets satisfy the condition, because the "
            "gt_penalty term in the cost function enforces it.")
        add("")
    sign = ctx.get("sign_summary")
    if sign is not None:
        add("**Sign interference (Model 3).** The signed coefficients do not decrease FS recovery at full N. "
            f"Baseline LinearSVC recall is {sign['signed_svc']:.2f} (signed) vs. {sign['unsigned_svc']:.2f} "
            f"(unsigned), and ANOVA recall is {sign['signed_anova']:.2f} vs. {sign['unsigned_anova']:.2f}. "
            f"Section 4.6 explains why: the features of Model 3 are independent, so the sign of ${BETA_J}$ does "
            "not change the marginal signal of feature $j$.")
        add("")

    # ------------------------------------------------------------------ 2
    add("## 2. Experimental Setup and Technical Specifications")
    add("")
    add("### 2.1 Data models")
    add("")
    setup = pd.DataFrame([
        {"Model": "Model 1 (Spiked Covariance)", "Generator": "`generate_spiked_covariance_dataset`",
         "P": "5000", "|GT|": "5", "Signal": r"$n_{\mathrm{spikes}} = 5$, local $\mathrm{SNR} = 3.0$ on the GT columns, positive_rate = 0.5",
         "Pool / test / holdout": "200 / 200 / 200", "FS budget k": "5"},
        {"Model": "Model 2 (Madelon)", "Generator": "`generate_madelon_like_dataset`",
         "P": "2000", "|GT|": "10", "Signal": "class_sep = 1.3, hypercube, 2 clusters per class, no redundant or repeated features, flip_y = 0.01",
         "Pool / test / holdout": "250 / 250 / 250", "FS budget k": "10"},
        {"Model": "Model 3 (Sparse Linear)", "Generator": "`generate_linear_snr_dataset(signed_beta=True)`",
         "P": "5000", "|GT|": "5",
         "Signal": r"$X_{ij} \sim N(0, 1)$ iid, $\beta^*_j \sim U\{-1, +1\}$, $\mathrm{SNR} = \mathrm{std}(X\beta^*) / \sigma = 3.0$, median split",
         "Pool / test / holdout": "200 / 200 / 200", "FS budget k": "5"},
    ])
    table(setup, "Data models and splits. N (Sample Size) in the result tables is the number of pool samples a method keeps.")
    add("Model 2 keeps the Report 4 Madelon configuration (N = 500, 250 pool / 250 test), regenerated per seed. We draw the 250 holdout "
        "samples from the same generator call. For each seed, the generator makes all splits from one "
        "dataset. A stratified split then separates holdout, test and pool.")
    add("")
    add("### 2.2 Cost function (unchanged from Report 4)")
    add("")
    add("SA and GA minimize the dual-constraint cost of `build_subset_evaluator` in `src/hardening.py`. For a "
        r"sample mask $w \in \{0, 1\}^{N_{\mathrm{pool}}}$:")
    add("")
    for equation in (
        r"\text{selected\_N} = \sum_{i} w_i",
        r"\text{minority\_ratio} = \frac{\min(N_1, N_0)}{\text{selected\_N}}",
        r"\text{size\_penalty} = 1000 \cdot \max\left(0,\; 50 - \text{selected\_N}\right)",
        r"\text{balance\_penalty} = 1000 \cdot \max\left(0,\; 0.40 - \text{minority\_ratio}\right)",
        rf"\text{{gt\_penalty}} = 1000 \cdot \max\left(0,\; 0.90 - {AUC_GT}\right)",
        rf"\text{{hardness\_penalty}} = 1000 \cdot \max\left(0,\; \max({AUC_ALL}, {AUC_FS}) - 0.70\right)",
        r"\mathrm{Cost}(w) = \text{selected\_N} + \text{hardness\_penalty} + \text{gt\_penalty} + \text{size\_penalty} + \text{balance\_penalty}",
    ):
        add(f"$${equation}$$")
        add("")
    add("Inside the search loop, a fast ANOVA selector (k = |GT|) estimates AUC_AFTER_FS. The selected_N term "
        "makes the optimizer prefer the smallest feasible mask. Thus SA and GA usually stop at the N = 50 "
        "floor when they find a feasible mask.")
    add("")
    add("### 2.3 Evaluation protocol")
    add("")
    add("- **Classifier.** ExtraTrees (100 trees, class_weight = balanced). Depth 3 on the full P features; deeper trees on narrow GT or FS subsets.")
    add("- **AUC_all.** All P features. **AUC_gt.** Oracle classifier on the true GT features. **AUC_AFTER_FS.** Classifier on the k features from each FS selector (ANOVA, ExtraTrees, LinearSVC-L1), k = |GT|.")
    add("- **Best FS_Selector (tables in Section 3).** The selector with the highest seed-averaged AUC_AFTER_FS (Report 4 rule).")
    add(rf"- **Hard (seed-avg).** ${AUC_ALL} \le 0.70$, ${AUC_FS} \le 0.70$, and ${AUC_GT} \ge 0.90$, on seed means.")
    add(f"- **Control rows.** Each control row averages the {n_ctrl} random masks per seed first, then takes the mean and std over the 3 seeds, as for the other methods.")
    add(r"- **Random Peeling.** `peeling_procedure` with $\tau = 50$ and the fixed threshold 0.70.")
    add(f"- **Search budget.** {budget}. SA uses seed s; GA uses seed s + 1; the control masks use seed s + 1000.")
    add("")
    add("### 2.4 Size-matched control and statistical test")
    add("")
    add(f"For each seed and each optimizer, we draw {n_ctrl} control masks. Each control mask selects, at "
        "random and without replacement, the same number of class-0 samples and class-1 samples as the "
        "optimizer mask. Thus the control matches N_opt and the class balance. The only difference is how the "
        "samples are chosen.")
    add("")
    add("The test statistic is the AUC_AFTER_FS of the strongest selector per seed (the maximum over the "
        "three selectors). This is the conservative choice, because an attacker uses the best selector. For "
        f"each seed, with $R = {n_ctrl}$ control masks, the one-sided empirical p-value is:")
    add("")
    add(r"$$p = \frac{1 + \#\{r : \mathrm{AUC}^{\mathrm{ctrl}}_r \le \mathrm{AUC}^{\mathrm{opt}}\}}{R + 1}$$")
    add("")
    add(f"The smallest possible value is $1 / (R + 1) = {1 / (n_ctrl + 1):.3f}$. We combine the 3 seeds with "
        "Fisher's method. We also give a one-sided paired t-test (optimizer vs. control mean, 3 pairs), which "
        "has low power. We do the test on the test split and on the holdout split. Only the holdout result "
        "shows that the effect is a property of the selected samples and not of the search split.")
    add("")

    # ------------------------------------------------------------------ 3
    add("## 3. Benchmark Results and Size-Matched Control Comparisons")
    add("")
    for idx, model in enumerate(MODELS, start=1):
        m = ctx[model]
        s = m["summary"]
        base = _row(s, "Baseline")
        add(f"### 3.{idx} {MODEL_TITLES[model]}")
        add("")
        table(m["table"], f"{MODEL_TITLES[model]}: hardening results on the test split (mean ± std over 3 seeds).")
        figure(m["plot"], f"{MODEL_TITLES[model]}: method comparison (test split). Hatched bars are the size-matched random controls. Red dashed line: 0.70 hardness threshold (0.90 for AUC_gt). Gray dotted line: N = 50 floor.")
        table(m["table_holdout"], f"{MODEL_TITLES[model]}: the same masks scored on the independent holdout split.")
        gt_ok = base["auc_gt_all_mean"] >= MIN_GT_AUC
        lines = [
            f"Baseline (N = {base['dataset_size_n_mean']:.0f}) gives AUC_all = {_fmt(base['auc_all_mean'], base['auc_all_std'])}, "
            f"AUC_AFTER_FS = {_fmt(base['auc_after_fs_mean'], base['auc_after_fs_std'])} ({base['fs_selector']}), and "
            f"AUC_gt = {_fmt(base['auc_gt_all_mean'], base['auc_gt_all_std'])}. "
            + ("The GT signal is above the 0.90 floor, so the dataset starts easy for FS. " if gt_ok else
               "AUC_gt is below the 0.90 floor at full N, so the calibration does not fully satisfy the $\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.90$ target for this model. ")
        ]
        for opt, ctrl, short in OPTIMIZER_CONTROL:
            o, c = _row(s, opt), _row(s, ctrl)
            lines.append(
                f"{short} keeps N = {_fmt(o['dataset_size_n_mean'], o['dataset_size_n_std'], 1)} and gives "
                f"AUC_AFTER_FS = {o['auc_after_fs_mean']:.3f} (Hard: {'Yes' if o['hard'] else 'No'}). Its control "
                f"gives {c['auc_after_fs_mean']:.3f} (Hard: {'Yes' if c['hard'] else 'No'}). "
            )
        add("".join(lines))
        add("")
    add("### 3.4 Cross-track summary")
    add("")
    cross = []
    for model in MODELS:
        m = ctx[model]
        s = m["summary"]
        hard = _hard_methods(s, controls=False)
        hard_ctrl = _hard_methods(s, controls=True)
        hg, dg = _test(m, "holdout", "GA"), _dec(m, "holdout", "GA")
        cross.append({
            "Track": MODEL_TITLES[model],
            "Hard methods": ", ".join(hard) if hard else "none",
            "Hard controls": ", ".join(hard_ctrl) if hard_ctrl else "none",
            "GA N": f"{_row(s, 'Genetic Algorithm')['dataset_size_n_mean']:.0f}",
            "Hard methods (holdout)": ", ".join(_hard_methods(m["summary_holdout"], controls=False)) or "none",
            "GA - control (holdout)": f"{hg['delta']:+.3f}",
            "Fisher p (holdout)": _fmt_p(hg["fisher_p"]),
            "Selection share of drop (holdout)": "n/a" if pd.isna(dg["selection_share"]) else f"{100 * dg['selection_share']:.0f}%",
            "GA verdict": verdicts[model]["GA"],
        })
    table(pd.DataFrame(cross), "Cross-track summary. Verdict: adversarial = significant on holdout; test-only = significant on test only; size = no significant difference from the control.")

    # ------------------------------------------------------------------ 4
    add("## 4. Diagnostic Analysis and Adversarial Proof")
    add("")
    add("### 4.1 Optimizer vs. size-matched control")
    add("")
    add("The tables below compare each optimizer with its own control. The statistic is the strongest-selector "
        "AUC_AFTER_FS (Section 2.4). Thus the values can be a little higher than the winner-selector values in "
        "Section 3. The column 'Ctrl feasible (in-loop)' gives the fraction of control masks that the in-loop "
        "cost function marks as feasible (all penalties zero). A high value means that random masks of that "
        "size already satisfy the hardening constraints.")
    add("")
    for model in MODELS:
        table(ctx[model]["adv_table"], f"{MODEL_TITLES[model]}: optimizer vs. size-matched control.")
    figure(ctx["adv_plot"], f"Optimizer mask (star: test split, plus: holdout split) vs. the {n_ctrl} size-matched random masks (gray) per seed. A star below the gray cloud means that the optimizer found samples that are harder than random samples of the same size.")
    add("### 4.2 Drop decomposition: sample size vs. sample selection")
    add("")
    add("We split the drop in strongest-selector AUC_AFTER_FS from Baseline to the optimizer into two parts. "
        "The size effect is the drop that random samples of the same size give. The selection effect is the "
        "additional drop that the optimizer's choice of samples gives:")
    add("")
    add(r"$$\underbrace{A_{\mathrm{base}} - A_{\mathrm{opt}}}_{\text{total drop}} = \underbrace{\left(A_{\mathrm{base}} - A_{\mathrm{ctrl}}\right)}_{\text{size effect}} + \underbrace{\left(A_{\mathrm{ctrl}} - A_{\mathrm{opt}}\right)}_{\text{selection effect}}, \qquad \text{selection share} = \frac{A_{\mathrm{ctrl}} - A_{\mathrm{opt}}}{A_{\mathrm{base}} - A_{\mathrm{opt}}}$$")
    add("")
    add(r"Here $A$ is the strongest-selector AUC_AFTER_FS, averaged over the seeds.")
    add("")
    for model in MODELS:
        table(ctx[model]["dec_table"], f"{MODEL_TITLES[model]}: AUC_AFTER_FS drop decomposition (seed means).")
    add("### 4.3 Per-seed detail for GA")
    add("")
    for model in MODELS:
        table(ctx[model]["seed_table"], f"{MODEL_TITLES[model]}: per-seed GA detail with its matched control (strongest selector; p = one-sided empirical p-value).")
    add("### 4.4 Does GA achieve a significant drop compared to its size-matched control?")
    add("")
    for model in MODELS:
        m = ctx[model]
        tg, hg = _test(m, "test", "GA"), _test(m, "holdout", "GA")
        ts, hs = _test(m, "test", "SA"), _test(m, "holdout", "SA")
        dg = _dec(m, "holdout", "GA")
        feas = m["feas"].set_index("optimizer")
        v = verdicts[model]["GA"]
        text = (f"**{MODEL_TITLES[model]}.** GA vs. control: delta = {tg['delta']:+.3f} on test (Fisher p = "
                f"{_fmt_p(tg['fisher_p'])}, paired t p = {_fmt_p(tg['paired_t_p'])}) and {hg['delta']:+.3f} on "
                f"holdout (Fisher p = {_fmt_p(hg['fisher_p'])}, paired t p = {_fmt_p(hg['paired_t_p'])}). ")
        if v == "adversarial":
            n_min = sum(p <= 1 / (hg["n_controls"] + 1) + 1e-12 for p in hg["per_seed_p"])
            text += ("Yes. GA selects samples that are harder than random samples of the same size, and the "
                     "effect transfers to data that the search never saw. The evidence is moderate: on "
                     f"{n_min} of {hg['n_seeds']} seeds the GA mask is below all {hg['n_controls']} control "
                     "masks, but the paired t-test is not significant at 0.05 with 3 seeds. ")
        elif v == "test-only":
            text += ("Only on the search split. The advantage does not transfer to the holdout split. Thus GA "
                     "partly fits its selection to the test split that it optimizes on. ")
        else:
            text += ("No. The GA subset is not significantly harder than random subsets of the same size. ")
        if dg["total"] > 0:
            text += (f"On holdout, the size effect is {dg['size_effect']:+.3f} and the selection effect is "
                     f"{dg['selection_effect']:+.3f}. ")
        text += (f"GA finds a feasible mask (all in-loop penalties zero) on {feas.loc['GA', 'opt_feasible_seeds']} "
                 f"of {feas.loc['GA', 'n_seeds']} seeds and SA on {feas.loc['SA', 'opt_feasible_seeds']} of "
                 f"{feas.loc['SA', 'n_seeds']} seeds. {100 * feas.loc['GA', 'ctrl_feasible_frac']:.0f}% of the GA "
                 "control masks pass the in-loop constraints. ")
        for short, t_row in (("GA", tg), ("GA", hg), ("SA", ts), ("SA", hs)):
            if t_row["paired_t_p"] < 0.05 <= t_row["fisher_p"]:
                text += (f"Note: for {short} on the {t_row['split']} split, the paired t-test is significant "
                         f"(p = {_fmt_p(t_row['paired_t_p'])}) but Fisher's test is not. The {short} mask is a "
                         "little harder than the control on every seed, but it is never far below the control "
                         "distribution. ")
        text += (f"SA vs. control: delta = {ts['delta']:+.3f} on test (Fisher p = {_fmt_p(ts['fisher_p'])}) and "
                 f"{hs['delta']:+.3f} on holdout (Fisher p = {_fmt_p(hs['fisher_p'])}); verdict: "
                 f"{verdicts[model]['SA']}.")
        add(text)
        add("")
    add("**Statistical power.** With 3 seeds, the paired t-test has low power, and the per-seed empirical "
        f"p-value cannot go below {1 / (n_ctrl + 1):.3f}. Fisher's method combines the per-seed evidence and "
        "is the main test in this report. Its smallest possible value here is "
        f"{_fmt_p(stats.combine_pvalues([1 / (n_ctrl + 1)] * 3, method='fisher').pvalue)}.")
    add("")
    add("### 4.5 What the optimizer adds when the drop is a size effect: GT preservation")
    add("")
    gt_rows = []
    n_gt_higher = 0
    for model in MODELS:
        s, m = ctx[model]["summary"], ctx[model]
        for opt, ctrl, short in OPTIMIZER_CONTROL:
            o, c = _row(s, opt), _row(s, ctrl)
            n_gt_higher += int(o["auc_gt_all_mean"] > c["auc_gt_all_mean"])
            gt_rows.append({
                "Track": MODEL_TITLES[model],
                "Optimizer": short,
                "N": f"{o['dataset_size_n_mean']:.0f}",
                "AUC_gt optimizer": _fmt(o["auc_gt_all_mean"], o["auc_gt_all_std"]),
                "AUC_gt control": _fmt(c["auc_gt_all_mean"], c["auc_gt_all_std"]),
                "Ctrl feasible (in-loop)": f"{100 * m['feas'].set_index('optimizer').loc[short, 'ctrl_feasible_frac']:.0f}%",
                "Hard: optimizer / control": f"{'Yes' if o['hard'] else 'No'} / {'Yes' if c['hard'] else 'No'}",
            })
    table(pd.DataFrame(gt_rows), "Oracle AUC_gt of the optimizer mask vs. its size-matched control (test split, mean ± std over 3 seeds).")
    add("A random subset of the pool removes FS signal, but it also removes GT signal. The cost function "
        "penalizes $\\mathrm{AUC}_{\\mathrm{gt}} < 0.90$ (gt_penalty), so SA and GA keep subsets in which the GT is still learnable. "
        "The controls have no such constraint. Their AUC_gt is lower than the optimizer's in "
        f"{n_gt_higher} of {len(gt_rows)} rows of the table above. Thus, where the AUC_AFTER_FS advantage over the control is not significant, the "
        "optimizer still adds value: it reaches the same hardness as random sampling and keeps the GT "
        "signal. This is the dual-constraint property that a benchmark dataset needs. The low in-loop "
        "feasibility of the controls shows how often random sampling alone fails one of the constraints.")
    add("")
    add("### 4.6 Impact of STG sign interference on Sparse Linear Model recovery")
    add("")
    if ctx["sign_table"] is not None:
        table(ctx["sign_table"], "Model 3 Baseline (full pool, N = 200): unsigned vs. signed beta*, same seeds (the sign draw shifts the noise draw, so the datasets are not identical; mean ± std over 3 seeds).")
    add("The signed coefficients do not make FS recovery harder at full N. In Model 3, the features are "
        r"independent and have unit variance. The correlation of feature $j$ with the latent score "
        r"$y^* = X\beta^* + \varepsilon$ is:")
    add("")
    add(r"$$\mathrm{corr}\left(x_j, y^*\right) = \frac{\beta^*_j}{\mathrm{std}(y^*)}$$")
    add("")
    add(f"Its magnitude does not depend on the sign of ${BETA_J}$. Thus marginal "
        "selectors (ANOVA) and the linear L1 selector see the same signal strength for each active feature.")
    add("")
    add("The theory gives the same result. For sparse PCA, Brennan, Bresler and Huleihel (2018) show that a "
        "bias in the sign pattern of the planted vector changes the difficulty through a 'sum test'. If most nonzero "
        "entries of the planted vector have the same sign, a test that sums all entries of the empirical "
        r"covariance detects the signal at a spike strength of about $\theta \approx \sqrt{N} / k$ (their "
        "Appendix A.2). If the signs are balanced, the sum test fails. The sum test is better than the "
        r"efficient SDP test only when $k \gg \sqrt{N}$. In our setting, $k = 5$ and $k / \sqrt{N}$ = 0.35 to "
        "0.71 (Table in Section 5.2), so the sum test is weaker than the SDP test with or without balanced "
        f"signs. The same applies to Model 3: with all ${BETA_J} = +1$, the sum of all $P$ features "
        r"$S = \sum_{j=1}^{P} x_j$ correlates with $y^*$ at only:")
    add("")
    add(r"$$\mathrm{corr}\left(S, y^*\right) = \sqrt{\frac{k}{P\left(1 + 1/\mathrm{SNR}^2\right)}} = "
        f"{np.sqrt(5 / (5000 * (1 + 1 / 9))):.3f}$$")
    add("")
    add("No selector can use a correlation this small.")
    add("")
    add("Sign interference becomes important when active features are correlated. Then features with "
        "opposite signs can cancel in the marginal statistics. Model 1 has correlated active features (shared "
        "latent spikes), and its spike vectors come from a random orthonormal basis, so their signs are "
        "already mixed. Model 3 has independent features. To create real sign interference in Model 3, the "
        "next phase must add correlation between the active features (for example, a Toeplitz block on the "
        "GT columns).")
    add("")

    # ------------------------------------------------------------------ 5
    add("## 5. Theoretical Synthesis and Complexity Bounds")
    add("")
    add("### 5.1 Statistical and computational thresholds")
    add("")
    add("Brennan, Bresler and Huleihel (2018, Section 3) classify each planted sparse problem into three "
        "regimes. In the easy regime, a polynomial-time algorithm solves the task. In the hard regime, the "
        "planted clique conjecture implies that no polynomial-time algorithm solves the task, but an "
        "inefficient algorithm does. In the impossible regime, the task is information-theoretically "
        "impossible. In this report, the 'HH regime' is their hard regime. A good benchmark dataset for FS "
        f"sits in this regime: the GT is still present (${AUC_GT} \\ge 0.90$), but efficient selectors cannot "
        f"find it (${AUC_FS} \\le 0.70$).")
    add("")
    add("### 5.2 Model 1 and the planted clique lower bound")
    add("")
    add("Model 1 is a sparse spiked-covariance model. Berthet and Rigollet (2013) study the detection version "
        r"of sparse PCA: decide if the data has a $k$-sparse direction $v$ with variance $1 + \theta$. Over all "
        "tests, the optimal detection level is (their Corollary 4):")
    add("")
    add(r"$$\theta^* = \sqrt{\frac{k \log d}{n}}$$")
    add("")
    add("An SDP relaxation detects the spike in polynomial time at the level of their Theorem 5. With a "
        "reduction from planted clique, they show that no randomized polynomial-time test detects much below "
        r"it (their Corollary 9, for any $\alpha < 2$):")
    add("")
    add(r"$$\sqrt{\frac{k^{\alpha}}{n}} \le \theta^{\circ} \le \sqrt{\frac{k^2 \log d}{n}}$$")
    add("")
    add("Their conclusion: 'the price to pay for using randomized polynomial time tests for the sparse "
        r"detection problem is essentially of order $\sqrt{k}$'. Brennan et al. (2018, Figure 2, Type II) give "
        r"the same three regimes for $d = \Theta(n)$ and $k \ll \sqrt{n}$ (log factors omitted):")
    add("")
    add(r"$$\underbrace{\theta \ll \sqrt{k/n}}_{\text{impossible}}, \qquad \underbrace{\sqrt{k/n} \lesssim \theta \ll \sqrt{k^2/n}}_{\text{hard}}, \qquad \underbrace{\theta \gtrsim \sqrt{k^2/n}}_{\text{easy}}$$")
    add("")
    add(r"The next table gives these scales for $k = 5$ and $p = 5000$. Constants and log factors are "
        "omitted, so only the order of magnitude is meaningful.")
    add("")
    table(_theory_numbers(), "Sparse PCA spike-strength scales at the full pool (N = 200) and at the N = 50 floor (k = 5, p = 5000). Sources: Berthet and Rigollet (2013), Corollary 4 and Theorem 5; Brennan et al. (2018), Appendix A.2.")
    add("A decrease from N = 200 to N = 50 doubles both required spike strengths. The poly-time requirement is "
        r"always $\sqrt{k} = 2.2$ times the statistical requirement. Thus, for a fixed spike strength, a smaller N "
        "first crosses the poly-time threshold and only later the statistical threshold. The interval between "
        "the two crossings is the hard regime. Each decrease in N moves Model 1 toward it, before any sample "
        "selection. The size effect in Section 4.2 measures this movement directly.")
    add("")
    add("**Limits of this link.** (1) The results are asymptotic; the papers give no numerical thresholds for "
        "N = 50 to 200. (2) They are about detection of the spike, not about support recovery or "
        "classification of a label. In Model 1, y depends on the latent factors, and FS must recover the "
        r"support of the spikes. (3) Berthet and Rigollet assume the sparse regime $k \le d^{0.49}$ and "
        r"$n < d$; Brennan et al. use $d = \Theta(n)$. Model 1 has $d = 5000 \gg N$, and $k / \sqrt{N}$ is 0.35 "
        r"to 0.71, near the boundary of the $k \ll \sqrt{n}$ regime. (4) Model 1 has 5 spikes, not one. Thus the bounds explain "
        "the direction of the size effect, not its exact size.")
    add("")
    add("### 5.3 Model 3 and sparse linear regression")
    add("")
    add("The two papers above do not treat sparse linear regression. Brennan et al. (2018) cite Zhang, "
        "Wainwright and Jordan (2014) for lower bounds on polynomial-time algorithms for sparse linear "
        "regression, but this report does not use that paper directly. The following sample-size scales come "
        "from Wainwright (2009) and are **not checked against the source papers** for this report:")
    add("")
    add(r"$$N_{\mathrm{IT}} \approx \frac{k \log(p / k)}{\log(1 + \mathrm{SNR})} \approx 25, \qquad N_{\mathrm{Lasso}} \approx 2k \log(p - k) \approx 85 \qquad (k = 5,\; p = 5000,\; \mathrm{SNR} = 3)$$")
    add("")
    add("If these scales are correct, the N = 50 floor is between the two, and N = 50 is in the hard regime "
        "for Model 3 before any sample selection. This agrees with two results: "
        f"{100 * m3['feas']['ctrl_feasible_frac'].min():.0f}-{100 * m3['feas']['ctrl_feasible_frac'].max():.0f}% "
        "of the random masks with N = 50 already pass all in-loop constraints, and size causes most of the "
        "drop for Model 3 (Section 4.2). The binary labels (median split) remove more information, so the "
        "real thresholds are higher than these values for continuous $y$.")
    add("")
    add("### 5.4 Model 2 and hypercube (parity-like) structure")
    add("")
    add("Madelon puts each class on vertices of a hypercube in the GT dimensions. The class depends on a "
        r"joint pattern of the GT features, as in sparse parity. For $k$-sparse parity, statistical-query "
        r"methods (which include marginal and correlation tests) need on the order of $p^k$ operations (Kearns, "
        "1998; Blum et al., 2003; **not checked against the source papers** for this report). ANOVA and LinearSVC use first-order signal. ExtraTrees importance can use "
        "interactions, but at k = |GT| it also ranks features mostly by their first-order "
        "(marginal) signal. A sample subset can remove the marginal signal of the GT features and keep "
        "their joint signal. The oracle classifier uses the joint signal, so AUC_gt stays high. This is a "
        "mechanism for true adversarial selection that does not depend on sample size. It agrees with the "
        "result that Model 2 shows the largest selection effect.")
    add("")
    add("### 5.5 Limits of the theoretical link")
    add("")
    add("The lower bounds above apply to random samples from the model. The size-matched controls are such "
        "random samples, so the bounds explain the size effect. The SA and GA masks are not random: they are "
        "adversarial and chosen with labels. The two papers in `parpers/` do not treat adversarially selected "
        "subsets, and we do not know of a lower bound that applies to them. The selection effect in Section 4 is an empirical result, not a consequence of these bounds.")
    add("")

    # ------------------------------------------------------------------ 6
    add("## 6. Conclusions and Next Steps")
    add("")
    add("### 6.1 Conclusions")
    add("")
    for model in MODELS:
        v = verdicts[model]["GA"]
        dg = _dec(ctx[model], "holdout", "GA")
        share = "" if pd.isna(dg["selection_share"]) else f" Selection share of the holdout drop: {100 * dg['selection_share']:.0f}%."
        add(f"- **{MODEL_TITLES[model]}:** the GA collapse is {VERDICT_TEXT[v]}.{share}")
    add("- **Hardness is marginal on new data.** " + _holdout_hard_paragraph(ctx).split("** ", 1)[1])
    add("- **The N = 50 floor is a strong source of hardness by itself.** Compare each optimizer with its size-matched control before you claim that a hardening method is effective. The controls in this report make this comparison for all methods.")
    add("- **Signed coefficients (STG style) do not change Model 3 difficulty** while the features are independent (Section 4.6).")
    add("- **The holdout split is necessary.** The search optimizes the test-split AUC, so test-split results alone overestimate the selection effect when the advantage does not transfer.")
    add("")
    add("### 6.2 Next steps")
    add("")
    add("- **Make the cost function control-aware.** Report hardness relative to random masks of the same size, so that the optimizer gets credit only for the selection effect. (This report keeps the Report 4 cost function unchanged.)")
    add("- **Add a validation split to the search loop.** Optimize on one split and keep the test split for scoring only, so that the reported AUC is not the optimized quantity. Add a safety margin to the constraints (for example, $\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.92$ in the search) so that the $\\mathrm{AUC}_{\\mathrm{gt}} \\ge 0.90$ floor also holds on new data.")
    add("- **Increase the number of seeds** (for example, 10) and the number of controls (for example, 100). This gives more power to the paired test and a smaller minimum empirical p-value.")
    add("- **Add correlation between the active features of Model 3** to create real sign interference (Section 4.6).")
    add("- **Map the size effect directly.** Score random masks at N = 50, 75, 100, 150 to find where each model enters the HH regime without any selection.")
    add("")
    add("### 6.3 Reproducibility")
    add("")
    add("- Runner: `run_phase_5_0_0_benchmark.py --model {model1,model2,model3}` (launch script: `run_phase500.sh`). Report builder: `build_report_5_0_0.py`.")
    for key, run_dir in ctx["run_dirs"].items():
        add(f"- Run directory ({key}): `{run_dir}`")
    add("")
    add("### References")
    add("")
    add("Checked against the PDFs in `parpers/`:")
    add("")
    add("- Berthet, Q., and Rigollet, P. (2013). Complexity theoretic lower bounds for sparse principal component detection. COLT 2013, JMLR W&CP 30:1046-1066.")
    add("- Brennan, M., Bresler, G., and Huleihel, W. (2018). Reducibility and computational lower bounds for problems with planted sparse structure. COLT 2018, PMLR 75:1-119.")
    add("")
    add("Cited from the bibliography of Brennan et al. (2018); content not checked:")
    add("")
    add("- Zhang, Y., Wainwright, M. J., and Jordan, M. I. (2014). Lower bounds on the performance of polynomial-time algorithms for sparse linear regression. COLT 2014, 921-948.")
    add("")
    add("Not checked against the source papers for this report:")
    add("")
    add("- Blum, A., Kalai, A., and Wasserman, H. (2003). Noise-tolerant learning, the parity problem, and the statistical query model. JACM.")
    add("- Kearns, M. (1998). Efficient noise-tolerant learning from statistical queries. JACM.")
    add("- Wainwright, M. J. (2009a). Sharp thresholds for high-dimensional and noisy sparsity recovery using L1-constrained quadratic programming (Lasso). IEEE Trans. Inf. Theory.")
    add("- Wainwright, M. J. (2009b). Information-theoretic limits on sparsity recovery in the high-dimensional and noisy setting. IEEE Trans. Inf. Theory.")
    add("- Yamada, Y., Lindenbaum, O., Negahban, S., and Kluger, Y. (2020). Feature selection using stochastic gates. ICML.")
    add("")
    return "\n".join(out)


# ----------------------------------------------------------------------------- main


def main() -> None:
    args = _parse_args()
    phase_root = Path(args.phase_root).expanduser().resolve()
    frames, run_dirs, ablation = _load(phase_root)
    plots_dir = ensure_dir(phase_root / "report_plots")
    md_path = Path(args.markdown_output).expanduser().resolve()
    docx_path = Path(args.docx_output).expanduser().resolve()
    ensure_dir(md_path.parent)

    import json

    ctx: dict = {
        "run_dirs": run_dirs,
        "config": {},
        "sign_summary": None,
    }
    for model in MODELS:
        config_path = run_dirs[model] / "config.json"
        if config_path.exists():
            ctx["config"][model] = json.loads(config_path.read_text())
        else:  # run still in progress: config.json is written at the end of a run
            print(f"WARNING: {config_path} missing (unfinished run); using the runner's default budget.")
            ctx["config"][model] = {"n_controls": 20, "sa_iters": 1000, "ga_pop_size": 50, "ga_generations": 40}
    if ablation is not None:
        def _recall(df: pd.DataFrame, sel: str) -> float:
            return float(df.loc[(df["method"] == "Baseline") & (df["fs_selector"] == sel), "recall_fs"].mean())

        ctx["sign_summary"] = {
            "signed_svc": _recall(frames["model3"], "LinearSVC"),
            "unsigned_svc": _recall(ablation, "LinearSVC"),
            "signed_anova": _recall(frames["model3"], "ANOVA"),
            "unsigned_anova": _recall(ablation, "ANOVA"),
        }
    for model in MODELS:
        df = frames[model]
        summary = _summarize(df)
        summary_hold = _summarize(df, "_holdout")
        tests = _adversarial_tests(df)
        feas = _control_feasibility(df)
        dec = _decomposition(df)
        plot = plots_dir / f"{model}_comparison.png"
        _plot_model(summary, MODEL_TITLES[model], plot)
        ctx[model] = {
            "summary": summary,
            "summary_holdout": summary_hold,
            "table": _results_table(summary),
            "table_holdout": _results_table(summary_hold),
            "tests": tests,
            "feas": feas,
            "adv_table": _adversarial_table(tests, feas),
            "dec": dec,
            "dec_table": _decomposition_table(dec),
            "seed_table": _per_seed_table(df, tests),
            "plot": plot,
        }
        summary.to_csv(plots_dir / f"{model}_summary_mu_sigma.csv", index=False)
        tests.to_csv(plots_dir / f"{model}_adversarial_tests.csv", index=False)
        print(f"\n=== {MODEL_TITLES[model]} (test split) ===")
        print(_md_table(ctx[model]["table"]))
        print(f"\n--- {MODEL_TITLES[model]}: optimizer vs. size-matched control ---")
        print(_md_table(ctx[model]["adv_table"]))
        print(f"\n--- {MODEL_TITLES[model]}: AUC_AFTER_FS drop decomposition ---")
        print(_md_table(ctx[model]["dec_table"]))
        print(f"\n--- {MODEL_TITLES[model]}: GA per-seed detail ---")
        print(_md_table(ctx[model]["seed_table"]))
    adv_plot = plots_dir / "adversarial_proof.png"
    _plot_adversarial(frames, adv_plot)
    ctx["adv_plot"] = adv_plot
    ctx["sign_table"] = _sign_table(frames["model3"], ablation) if ablation is not None else None
    if ctx["sign_table"] is not None:
        print("\n=== Model 3 sign-interference ablation (baseline) ===")
        print(_md_table(ctx["sign_table"]))

    markdown = _build_markdown(ctx, md_path.parent)
    md_path.write_text(markdown, encoding="utf-8")
    _render_docx(markdown, md_path.parent, docx_path)
    print(f"\nSaved Report 5.0.0:\n- markdown: {md_path}\n- docx: {docx_path}")


if __name__ == "__main__":
    main()
