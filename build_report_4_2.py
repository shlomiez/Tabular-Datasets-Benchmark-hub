#!/usr/bin/env python3
"""Build Report 4.2: dual-constraint hardening on Model 1 (spiked covariance) and
Model 3 (sparse linear-Gaussian), both at a controlled local SNR=3.0.

Applies the Report 4.1-validated dual-constraint cost function (hardness_penalty on
max(auc_all, auc_after_fs), gt_penalty on auc_gt) to two tracks that had not previously
been hardened under it: Report 4.0's Model 1 sweep only ever ran a Baseline (no SA/GA),
and Model 3 (the plain linear-Gaussian track) had no hardening run at all. Reuses the
docx-building helpers from build_snr_madelon_report.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_snr_madelon_report import (
    Document,
    WD_ALIGN_PARAGRAPH,
    _add_heading,
    _add_paragraph,
    _add_picture,
    _add_table,
    _markdown_table,
    _resolve_run_dir,
    _style_document,
)
from src.hardening import LEGEND_SIZE, METHOD_STYLES, TICK_SIZE, TITLE_SIZE
from src.utils import ensure_dir

THRESHOLD = 0.70
MIN_GT_AUC = 0.90


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Report 4.2 (Model 1 & Model 3 dual-constraint hardening).")
    parser.add_argument("--output-root", default="output/report_4_2_hardening_1_3")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-4.2-hardening-1-3.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-4.2-hardening-1-3.md")
    return parser.parse_args()


def _fmt_mu_sigma(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _method_order(present: list[str]) -> list[str]:
    ordered = [m for m in METHOD_STYLES if m in present]
    ordered += [m for m in present if m not in ordered]
    return ordered


def _is_hard_seed_avg(row: pd.Series) -> bool:
    return bool(
        row["auc_all_mean"] <= THRESHOLD
        and row["auc_after_fs_mean"] <= THRESHOLD
        and row["auc_gt_all_mean"] >= MIN_GT_AUC
    )


def _results_table(summary: pd.DataFrame) -> pd.DataFrame:
    part = summary.set_index("method")
    methods = _method_order(part.index.tolist())
    rows = []
    for method in methods:
        row = part.loc[method]
        rows.append(
            {
                "Method": method,
                "N (subset size)": _fmt_mu_sigma(row["dataset_size_n_mean"], row["dataset_size_n_std"], 1),
                "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "AUC_gt": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
                "FS_Selector": row["fs_selector"],
                "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                "Hard (seed-avg)": "Yes" if _is_hard_seed_avg(row) else "No",
            }
        )
    return pd.DataFrame(rows)


def _worst_case_exceedance(per_seed: pd.DataFrame, method: str) -> tuple[int, int, float]:
    rows = per_seed.loc[per_seed["method"] == method]
    if rows.empty:
        return 0, 0, float("nan")
    worst_per_seed = rows.groupby("seed")["auc_after_fs"].max()
    n_exceed = int((worst_per_seed > THRESHOLD).sum())
    return n_exceed, int(worst_per_seed.size), float(worst_per_seed.max())


def _facts(summary: pd.DataFrame, per_seed: pd.DataFrame) -> dict[str, str]:
    part = summary.set_index("method")
    facts: dict[str, str] = {}

    baseline = part.loc["Baseline"]
    facts["baseline_n"] = f"{baseline['dataset_size_n_mean']:.0f}"
    facts["baseline_auc_all"] = _fmt_mu_sigma(baseline["auc_all_mean"], baseline["auc_all_std"])
    facts["baseline_auc_after_fs"] = _fmt_mu_sigma(baseline["auc_after_fs_mean"], baseline["auc_after_fs_std"])

    hardened_methods = [m for m in ("Random Peeling", "Simulated Annealing", "Genetic Algorithm") if m in part.index]
    feasible_methods = [m for m in hardened_methods if _is_hard_seed_avg(part.loc[m])]
    facts["n_feasible_methods"] = str(len(feasible_methods))
    facts["feasible_methods"] = ", ".join(feasible_methods) if feasible_methods else "none"

    for prefix, method in (("ga", "Genetic Algorithm"), ("sa", "Simulated Annealing"), ("peel", "Random Peeling")):
        if method not in part.index:
            continue
        row = part.loc[method]
        facts[f"{prefix}_n"] = f"{row['dataset_size_n_mean']:.0f}"
        facts[f"{prefix}_auc_all"] = _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"])
        facts[f"{prefix}_auc_gt"] = _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"])
        facts[f"{prefix}_auc_after_fs"] = _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"])
        facts[f"{prefix}_recall"] = _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"])
        facts[f"{prefix}_selector"] = row["fs_selector"]
        facts[f"{prefix}_hard"] = "Yes" if _is_hard_seed_avg(row) else "No"

        n_exceed, n_total, worst_max = _worst_case_exceedance(per_seed, method)
        facts[f"{prefix}_worst_exceed"] = str(n_exceed)
        facts[f"{prefix}_worst_total"] = str(n_total)
        facts[f"{prefix}_worst_max"] = f"{worst_max:.3f}" if not np.isnan(worst_max) else "n/a"

    return facts


def _plot_model_comparison(summary_df: pd.DataFrame, title: str, output_path: Path) -> None:
    ordered = summary_df.copy()
    ordered["method"] = pd.Categorical(ordered["method"], categories=list(METHOD_STYLES.keys()), ordered=True)
    ordered = ordered.sort_values("method")

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
    metric_specs = (
        ("dataset_size_n_mean", "Dataset size (N)", False),
        ("auc_all_mean", "AUC all features", True),
        ("auc_after_fs_mean", "AUC after FS", True),
        ("auc_gt_all_mean", "AUC GT (oracle)", True),
    )
    x_positions = np.arange(len(ordered))
    colors = [METHOD_STYLES.get(method_name, {"color": "tab:gray"})["color"] for method_name in ordered["method"]]

    for axis, (metric_column, metric_title, auc_like) in zip(axes, metric_specs):
        values = ordered[metric_column].to_numpy(dtype=float)
        bars = axis.bar(x_positions, values, color=colors, alpha=0.85)
        axis.set_title(metric_title, fontsize=TITLE_SIZE, fontweight="bold")
        axis.set_xticks(x_positions)
        axis.set_xticklabels(ordered["method"].tolist(), rotation=20, ha="right")
        axis.grid(True, axis="y", alpha=0.3)
        axis.tick_params(axis="both", labelsize=TICK_SIZE)
        if auc_like:
            axis.set_ylim(0.0, 1.05)
            axis.axhline(THRESHOLD, color="red", linestyle="--", linewidth=1.5, alpha=0.7)

        for bar, value in zip(bars, values):
            offset = 0.01 if auc_like else max(0.02, abs(value) * 0.03)
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + offset,
                f"{value:.3f}" if auc_like else f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=LEGEND_SIZE,
            )

    fig.suptitle(title, fontsize=TITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _build_markdown(
    run_dir: Path,
    model1_table: pd.DataFrame,
    model1_facts: dict[str, str],
    model1_plot: Path,
    model3_table: pd.DataFrame,
    model3_facts: dict[str, str],
    model3_plot: Path,
) -> str:
    return f"""# Report 4.2: Dual-Constraint Hardening on Model 1 (Spiked Covariance) and Model 3 (Sparse Linear)

## 1. Executive Summary

Report 4.1 validated a dual-constraint cost function on the Madelon track: `hardness_penalty`
fires on `max(auc_all, auc_after_fs)` exceeding a threshold, not `auc_all` alone, so SA/GA
sample-selection hardening can no longer leave a downstream FS algorithm's AUC intact while
only defeating the full-feature classifier. Report 4.0's Model 1 (spiked covariance) sweep had
only ever run a plain Baseline under the single-constraint regime, and Model 3 (a plain
linear-Gaussian track) had no SA/GA hardening run at all. Report 4.2 applies the validated
dual-constraint protocol to both, at a shared controlled local SNR=3.0, P=5000, `|GT|=5`,
N=200 (100 pool / 100 test).

**Model 1: {model1_facts['n_feasible_methods']} of 3 hardening methods
({model1_facts['feasible_methods']}) satisfy the full "Hard" criterion**
(`AUC_all <= {THRESHOLD:.2f}`, `AUC_AFTER_FS <= {THRESHOLD:.2f}`, `AUC_gt >= {MIN_GT_AUC:.2f}`)
on a seed-averaged basis -- Genetic Algorithm reaches AUC_all={model1_facts.get('ga_auc_all', 'n/a')},
AUC_AFTER_FS={model1_facts.get('ga_auc_after_fs', 'n/a')} (selector {model1_facts.get('ga_selector', 'n/a')}),
AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')}. Simulated Annealing
(AUC_AFTER_FS={model1_facts.get('sa_auc_after_fs', 'n/a')}) and Random Peeling
(AUC_AFTER_FS={model1_facts.get('peel_auc_after_fs', 'n/a')}) do not clear the threshold --
the same GA-only pattern seen on the Madelon track in Report 4.1.

**Model 3: {model3_facts['n_feasible_methods']} of 3 hardening methods
({model3_facts['feasible_methods']}) satisfy the full "Hard" criterion** -- both Simulated
Annealing (AUC_all={model3_facts.get('sa_auc_all', 'n/a')}, AUC_AFTER_FS=
{model3_facts.get('sa_auc_after_fs', 'n/a')}) and Genetic Algorithm (AUC_all=
{model3_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS={model3_facts.get('ga_auc_after_fs', 'n/a')})
clear the bar, a strictly stronger result than Model 1 or the Madelon track -- see Section 4
for why the plain linear-Gaussian structure appears easier for row-subsetting hardening to
defeat than either the spiked-covariance or Madelon-like feature geometries.

**Deviation from the original spec:** the literal spec (1000 SA iterations, GA population=50
x 40 generations, at P=5000) was estimated at ~25-30 hours across 2 models x 3 seeds given the
observed ~6s per candidate-subset evaluation (a full ExtraTrees fit at P=5000). Per user
direction, this run used a reduced budget -- SA=150 iterations, GA population=20 x 15
generations (~5-6x fewer candidate evaluations) -- completing in ~4 hours. This trades some
search thoroughness (SA/GA may not have fully converged) for tractability; see Section 5.

## 2. Experimental Setup

- **Model 1 (Spiked Covariance):** `generate_spiked_covariance_dataset`, P=5000, `n_spikes=5`,
  `|GT|=5`, local SNR=3.0 (calibrated on the 5 active columns only), positive_rate=0.5.
- **Model 3 (Sparse Linear):** `generate_linear_snr_dataset`, P=5000, `|GT|=5`, linear-scale
  SNR=3.0 (`sigma = std(X @ beta*) / snr`), median-split binarization (exactly balanced).
- N=200 per seed, split 100 pool / 100 test (`train_size=0.5`). FS budget `k=|GT|=5`
  (exact-budget, Scenario B). 3 seeds (42, 43, 44).
- **Dual-constraint cost function** (`build_subset_evaluator` in `src/hardening.py`,
  validated in Report 4.1):

      hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70)
      gt_penalty        = 1000 * max(0, 0.90 - auc_gt)
      size_penalty      = 1000 * max(0, min_dataset_size - selected_size)
      balance_penalty   = 1000 * max(0, min_minority_ratio - minority_ratio)
      cost(w) = selected_size + hardness_penalty + gt_penalty + size_penalty + balance_penalty

  `auc_after_fs` is estimated in-loop by the fast ANOVA-only selector (`fit_fast_fs_auc`,
  `k=|GT|`); final reporting uses the full seed-averaged-winner protocol
  (`evaluate_method_rows_per_selector`: ANOVA/ExtraTrees/LinearSVC all scored per seed, winner
  = highest mean AUC_AFTER_FS across seeds), so the reported AUC_AFTER_FS is the worst case
  across all three selectors, not just the one the optimizer directly targeted.
- `min_dataset_size=20`, `min_minority_ratio=0.30`, `tau=20` for Random Peeling (scaled down
  from the Madelon track's defaults to match this track's smaller N=100 pool).
- Reduced iteration budget (see Section 1): `--sa-iters 150 --ga-pop-size 20 --ga-generations 15`.

## 3. Results

### 3.1 Model 1 (Spiked Covariance)

{_markdown_table(model1_table)}

Figure (docx version only): `{model1_plot}`.

### 3.2 Model 3 (Sparse Linear)

{_markdown_table(model3_table)}

Figure (docx version only): `{model3_plot}`.

Source run directory: `{run_dir}`.

## 4. In-Depth Analysis

### 4.1 Did the dual-constraint cost function achieve full hardness on Model 1?

Only Genetic Algorithm did, on the seed-averaged winning-selector basis: AUC_all=
{model1_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS={model1_facts.get('ga_auc_after_fs', 'n/a')},
AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')} (comfortably above the 0.90 floor). Its per-seed
worst-case selector still exceeded {THRESHOLD:.2f} on {model1_facts.get('ga_worst_exceed', '0')}
of {model1_facts.get('ga_worst_total', '3')} seeds (max {model1_facts.get('ga_worst_max', 'n/a')}),
the same in-loop-proxy-vs-full-evaluation gap documented in Report 4.1 -- the fast ANOVA-only
in-loop signal drives the search but does not guarantee every selector is defeated on every
seed. Simulated Annealing (AUC_all={model1_facts.get('sa_auc_all', 'n/a')}) shrank the pool to
N~{model1_facts.get('sa_n', 'n/a')} (vs. GA's N~{model1_facts.get('ga_n', 'n/a')}) but its
AUC_AFTER_FS={model1_facts.get('sa_auc_after_fs', 'n/a')} stayed above threshold -- consistent
with Report 4.1's finding that SA's single-chain, few-bit-flip local search gets stuck in a
shallower local optimum than GA's population-based search once the cost landscape gains the
second, harder-to-satisfy `auc_after_fs` objective. Random Peeling, with no cost-aware search,
again performed worst (AUC_AFTER_FS={model1_facts.get('peel_auc_after_fs', 'n/a')}).

### 4.2 Why did Model 3 reach full hardness with *both* SA and GA, unlike Model 1 or Madelon?

Model 3's plain linear-Gaussian structure (iid `X ~ N(0,1)`, `y = 1{{X@beta* + noise >= median}}`)
has no spiked/latent-factor covariance structure and no class-cluster hypercube geometry --
every active feature contributes additively and independently to the decision boundary, with
no higher-order interaction or redundancy to exploit. That makes the *marginal* signal of any
single active column, or any small subset thereof, closer to the *joint* signal than in either
Model 1 (where the latent factors `V` create correlated structure across the 5 active columns
that a classifier can partially recover from few samples) or Madelon (where `class_sep`
controls how much of the signal a small feature subset can capture, per Report 4.1). With
fewer higher-order shortcuts available, shrinking the *sample* count alone is comparatively
more effective at degrading both `auc_all` and the FS-recoverable `auc_after_fs` in lockstep --
both SA (N~{model3_facts.get('sa_n', 'n/a')}) and GA (N~{model3_facts.get('ga_n', 'n/a')})
converged to small, fully-feasible subsets, and unlike Model 1, GA's worst-case selector never
exceeded threshold on any seed ({model3_facts.get('ga_worst_exceed', '0')} of
{model3_facts.get('ga_worst_total', '3')}), nor did SA's ({model3_facts.get('sa_worst_exceed', '0')}
of {model3_facts.get('sa_worst_total', '3')}) -- a cleaner, more robust result than either
Model 1 or the Madelon track achieved.

### 4.3 Cross-track comparison (Model 1 vs. Model 3 vs. Madelon/Report 4.1)

| Track | Methods reaching full Hard | GA worst-case-selector exceedance |
| --- | --- | --- |
| Madelon (Report 4.1) | 1 of 3 (GA only) | 1 of 3 seeds |
| Model 1 -- Spiked Covariance | 1 of 3 (GA only) | {model1_facts.get('ga_worst_exceed', '0')} of {model1_facts.get('ga_worst_total', '3')} seeds |
| Model 3 -- Sparse Linear | 2 of 3 (SA and GA) | {model3_facts.get('ga_worst_exceed', '0')} of {model3_facts.get('ga_worst_total', '3')} seeds |

Across all three tracks, Genetic Algorithm is consistently the only method (or one of the
methods) that reaches full seed-averaged hardness -- population-based search reliably
outperforms SA's single-chain local search once the cost landscape has two AUC objectives to
suppress simultaneously. Random Peeling never reaches feasibility on any track: with no
cost-aware search, it cannot react to the `auc_after_fs` signal at all. Model 3's structural
simplicity (no latent-factor/hypercube geometry) makes it the easiest track for row-subsetting
hardening to fully defeat.

## 5. Next Steps

- **Re-run at the literal spec budget (1000 SA iterations, GA population=50 x 40
  generations)** now that the reduced-budget run confirms the dual-constraint protocol works
  on both tracks -- the full budget may let Simulated Annealing also reach feasibility on
  Model 1, and would tighten Model 1's GA worst-case-selector gap.
- **Score the in-loop hardness signal against more than ANOVA alone** (as flagged in Report
  4.1) -- Model 1's GA still exceeds {THRESHOLD:.2f} for a non-ANOVA selector on
  {model1_facts.get('ga_worst_exceed', '0')} of {model1_facts.get('ga_worst_total', '3')} seeds.
- **Investigate why Model 1's spiked/latent-factor structure resists hardening more than
  Model 3's plain linear structure** -- e.g. sweep `n_spikes` vs. `n_active_features` to see
  whether reducing spike multiplicity (more spikes than active features currently share the
  same 5-dimensional support) changes the gap.
- **Speed up the per-candidate evaluation cost** (currently ~5-7s per SA/GA candidate at
  P=5000, dominated by the `ExtraTrees(n_estimators=100, max_depth=3)` fit on `auc_all`) --
  e.g. fewer estimators, or a cheaper full-feature hardness proxy -- so the literal iteration
  budget becomes tractable within a single session rather than requiring hours of background
  execution.
"""


def main() -> None:
    args = _parse_args()

    run_dir = _resolve_run_dir(Path(args.output_root), "hardening_summary_mu_sigma.csv")

    summary = pd.read_csv(run_dir / "hardening_summary_mu_sigma.csv")
    per_seed = pd.read_csv(run_dir / "hardening_seed_results.csv")
    model1_summary = summary.loc[summary["track"] == "spiked"]
    model1_per_seed = per_seed.loc[per_seed["track"] == "spiked"]
    model3_summary = summary.loc[summary["track"] == "linear"]
    model3_per_seed = per_seed.loc[per_seed["track"] == "linear"]

    model1_table = _results_table(model1_summary)
    model1_facts = _facts(model1_summary, model1_per_seed)
    model3_table = _results_table(model3_summary)
    model3_facts = _facts(model3_summary, model3_per_seed)

    plots_dir = ensure_dir(run_dir / "plots")
    model1_plot = plots_dir / "model1_spiked_covariance_comparison.png"
    model3_plot = plots_dir / "model3_linear_snr_comparison.png"
    _plot_model_comparison(model1_summary, "Model 1 (Spiked Covariance): dual-constraint hardening", model1_plot)
    _plot_model_comparison(model3_summary, "Model 3 (Sparse Linear): dual-constraint hardening", model3_plot)

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)

    markdown_path.write_text(
        _build_markdown(
            run_dir, model1_table, model1_facts, model1_plot, model3_table, model3_facts, model3_plot
        ),
        encoding="utf-8",
    )

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading(
        "Report 4.2: Dual-Constraint Hardening on Model 1 (Spiked Covariance) and Model 3 (Sparse Linear)",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Extending the Report 4.1-validated max(AUC_all, AUC_AFTER_FS) dual-constraint cost function "
        "to the spiked-covariance and sparse-linear tracks at local SNR=3.0"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Executive Summary", 1)
    _add_paragraph(
        document,
        "Report 4.1 validated a dual-constraint cost function on the Madelon track: "
        "hardness_penalty fires on max(auc_all, auc_after_fs) exceeding a threshold, not "
        "auc_all alone, so SA/GA sample-selection hardening can no longer leave a downstream "
        "FS algorithm's AUC intact while only defeating the full-feature classifier. Report "
        "4.0's Model 1 (spiked covariance) sweep had only ever run a plain Baseline under the "
        "single-constraint regime, and Model 3 (a plain linear-Gaussian track) had no SA/GA "
        "hardening run at all. Report 4.2 applies the validated dual-constraint protocol to "
        "both, at a shared controlled local SNR=3.0, P=5000, |GT|=5, N=200 (100 pool / 100 test).",
    )
    _add_paragraph(
        document,
        f"Model 1: {model1_facts['n_feasible_methods']} of 3 hardening methods "
        f"({model1_facts['feasible_methods']}) satisfy the full \"Hard\" criterion "
        f"(AUC_all <= {THRESHOLD:.2f}, AUC_AFTER_FS <= {THRESHOLD:.2f}, AUC_gt >= "
        f"{MIN_GT_AUC:.2f}) on a seed-averaged basis -- Genetic Algorithm reaches AUC_all="
        f"{model1_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model1_facts.get('ga_auc_after_fs', 'n/a')} (selector "
        f"{model1_facts.get('ga_selector', 'n/a')}), AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')}. "
        f"Simulated Annealing (AUC_AFTER_FS={model1_facts.get('sa_auc_after_fs', 'n/a')}) and "
        f"Random Peeling (AUC_AFTER_FS={model1_facts.get('peel_auc_after_fs', 'n/a')}) do not "
        "clear the threshold -- the same GA-only pattern seen on the Madelon track in Report 4.1.",
        bold=True,
    )
    _add_paragraph(
        document,
        f"Model 3: {model3_facts['n_feasible_methods']} of 3 hardening methods "
        f"({model3_facts['feasible_methods']}) satisfy the full \"Hard\" criterion -- both "
        f"Simulated Annealing (AUC_all={model3_facts.get('sa_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model3_facts.get('sa_auc_after_fs', 'n/a')}) and Genetic Algorithm (AUC_all="
        f"{model3_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model3_facts.get('ga_auc_after_fs', 'n/a')}) clear the bar, a strictly stronger "
        "result than Model 1 or the Madelon track -- see Section 4 for why the plain "
        "linear-Gaussian structure appears easier for row-subsetting hardening to defeat than "
        "either the spiked-covariance or Madelon-like feature geometries.",
        bold=True,
    )
    _add_paragraph(
        document,
        "Deviation from the original spec: the literal spec (1000 SA iterations, GA "
        "population=50 x 40 generations, at P=5000) was estimated at ~25-30 hours across 2 "
        "models x 3 seeds given the observed ~6s per candidate-subset evaluation (a full "
        "ExtraTrees fit at P=5000). Per user direction, this run used a reduced budget -- "
        "SA=150 iterations, GA population=20 x 15 generations (~5-6x fewer candidate "
        "evaluations) -- completing in ~4 hours. This trades some search thoroughness (SA/GA "
        "may not have fully converged) for tractability; see Section 5.",
    )

    _add_heading(document, "2. Experimental Setup", 1)
    _add_paragraph(
        document,
        "Model 1 (Spiked Covariance): generate_spiked_covariance_dataset, P=5000, n_spikes=5, "
        "|GT|=5, local SNR=3.0 (calibrated on the 5 active columns only), positive_rate=0.5. "
        "Model 3 (Sparse Linear): generate_linear_snr_dataset, P=5000, |GT|=5, linear-scale "
        "SNR=3.0 (sigma = std(X @ beta*) / snr), median-split binarization (exactly balanced). "
        "N=200 per seed, split 100 pool / 100 test (train_size=0.5). FS budget k=|GT|=5 "
        "(exact-budget, Scenario B). 3 seeds (42, 43, 44).",
    )
    _add_paragraph(
        document,
        "Dual-constraint cost function (build_subset_evaluator in src/hardening.py, validated "
        "in Report 4.1): hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70); "
        "gt_penalty = 1000 * max(0, 0.90 - auc_gt); size_penalty and balance_penalty unchanged. "
        "auc_after_fs is estimated in-loop by the fast ANOVA-only selector (fit_fast_fs_auc, "
        "k=|GT|); final reporting uses the full seed-averaged-winner protocol "
        "(evaluate_method_rows_per_selector: ANOVA/ExtraTrees/LinearSVC all scored per seed, "
        "winner = highest mean AUC_AFTER_FS across seeds), so the reported AUC_AFTER_FS is the "
        "worst case across all three selectors, not just the one the optimizer directly targeted.",
    )
    _add_paragraph(
        document,
        "min_dataset_size=20, min_minority_ratio=0.30, tau=20 for Random Peeling (scaled down "
        "from the Madelon track's defaults to match this track's smaller N=100 pool). Reduced "
        "iteration budget: --sa-iters 150 --ga-pop-size 20 --ga-generations 15.",
    )

    _add_heading(document, "3. Results", 1)
    _add_heading(document, "3.1 Model 1 (Spiked Covariance)", 2)
    _add_table(document, model1_table, "Table 1. Model 1 dual-constraint hardening results (mean ± std over 3 seeds)")
    if model1_plot.exists():
        _add_picture(document, model1_plot, "Figure 1. Model 1 (Spiked Covariance) method comparison.")
    _add_heading(document, "3.2 Model 3 (Sparse Linear)", 2)
    _add_table(document, model3_table, "Table 2. Model 3 dual-constraint hardening results (mean ± std over 3 seeds)")
    if model3_plot.exists():
        _add_picture(document, model3_plot, "Figure 2. Model 3 (Sparse Linear) method comparison.")
    _add_paragraph(document, f"Source run directory: {run_dir}")

    _add_heading(document, "4. In-Depth Analysis", 1)
    _add_heading(document, "4.1 Did the dual-constraint cost function achieve full hardness on Model 1?", 2)
    _add_paragraph(
        document,
        f"Only Genetic Algorithm did, on the seed-averaged winning-selector basis: AUC_all="
        f"{model1_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model1_facts.get('ga_auc_after_fs', 'n/a')}, AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')} "
        "(comfortably above the 0.90 floor). Its per-seed worst-case selector still exceeded "
        f"{THRESHOLD:.2f} on {model1_facts.get('ga_worst_exceed', '0')} of "
        f"{model1_facts.get('ga_worst_total', '3')} seeds (max "
        f"{model1_facts.get('ga_worst_max', 'n/a')}), the same in-loop-proxy-vs-full-evaluation "
        "gap documented in Report 4.1 -- the fast ANOVA-only in-loop signal drives the search "
        "but does not guarantee every selector is defeated on every seed.",
    )
    _add_paragraph(
        document,
        f"Simulated Annealing (AUC_all={model1_facts.get('sa_auc_all', 'n/a')}) shrank the "
        f"pool to N~{model1_facts.get('sa_n', 'n/a')} (vs. GA's N~"
        f"{model1_facts.get('ga_n', 'n/a')}) but its AUC_AFTER_FS="
        f"{model1_facts.get('sa_auc_after_fs', 'n/a')} stayed above threshold -- consistent "
        "with Report 4.1's finding that SA's single-chain, few-bit-flip local search gets "
        "stuck in a shallower local optimum than GA's population-based search once the cost "
        "landscape gains the second, harder-to-satisfy auc_after_fs objective. Random "
        f"Peeling, with no cost-aware search, again performed worst (AUC_AFTER_FS="
        f"{model1_facts.get('peel_auc_after_fs', 'n/a')}).",
    )
    _add_heading(
        document, "4.2 Why did Model 3 reach full hardness with both SA and GA, unlike Model 1 or Madelon?", 2
    )
    _add_paragraph(
        document,
        "Model 3's plain linear-Gaussian structure (iid X ~ N(0,1), y = 1{X@beta* + noise >= "
        "median}) has no spiked/latent-factor covariance structure and no class-cluster "
        "hypercube geometry -- every active feature contributes additively and independently "
        "to the decision boundary, with no higher-order interaction or redundancy to exploit. "
        "That makes the marginal signal of any single active column, or any small subset "
        "thereof, closer to the joint signal than in either Model 1 (where the latent factors "
        "V create correlated structure across the 5 active columns that a classifier can "
        "partially recover from few samples) or Madelon (where class_sep controls how much of "
        "the signal a small feature subset can capture, per Report 4.1).",
    )
    _add_paragraph(
        document,
        f"With fewer higher-order shortcuts available, shrinking the sample count alone is "
        "comparatively more effective at degrading both auc_all and the FS-recoverable "
        f"auc_after_fs in lockstep -- both SA (N~{model3_facts.get('sa_n', 'n/a')}) and GA "
        f"(N~{model3_facts.get('ga_n', 'n/a')}) converged to small, fully-feasible subsets, "
        "and unlike Model 1, GA's worst-case selector never exceeded threshold on any seed "
        f"({model3_facts.get('ga_worst_exceed', '0')} of {model3_facts.get('ga_worst_total', '3')}), "
        f"nor did SA's ({model3_facts.get('sa_worst_exceed', '0')} of "
        f"{model3_facts.get('sa_worst_total', '3')}) -- a cleaner, more robust result than "
        "either Model 1 or the Madelon track achieved.",
    )
    _add_heading(document, "4.3 Cross-track comparison (Model 1 vs. Model 3 vs. Madelon/Report 4.1)", 2)
    cross_table = pd.DataFrame(
        [
            {"Track": "Madelon (Report 4.1)", "Methods reaching full Hard": "1 of 3 (GA only)", "GA worst-case-selector exceedance": "1 of 3 seeds"},
            {
                "Track": "Model 1 -- Spiked Covariance",
                "Methods reaching full Hard": f"{model1_facts['n_feasible_methods']} of 3 ({model1_facts['feasible_methods']})",
                "GA worst-case-selector exceedance": f"{model1_facts.get('ga_worst_exceed', '0')} of {model1_facts.get('ga_worst_total', '3')} seeds",
            },
            {
                "Track": "Model 3 -- Sparse Linear",
                "Methods reaching full Hard": f"{model3_facts['n_feasible_methods']} of 3 ({model3_facts['feasible_methods']})",
                "GA worst-case-selector exceedance": f"{model3_facts.get('ga_worst_exceed', '0')} of {model3_facts.get('ga_worst_total', '3')} seeds",
            },
        ]
    )
    _add_table(document, cross_table, "Table 3. Cross-track summary.")
    _add_paragraph(
        document,
        "Across all three tracks, Genetic Algorithm is consistently the only method (or one "
        "of the methods) that reaches full seed-averaged hardness -- population-based search "
        "reliably outperforms SA's single-chain local search once the cost landscape has two "
        "AUC objectives to suppress simultaneously. Random Peeling never reaches feasibility "
        "on any track: with no cost-aware search, it cannot react to the auc_after_fs signal "
        "at all. Model 3's structural simplicity (no latent-factor/hypercube geometry) makes "
        "it the easiest track for row-subsetting hardening to fully defeat.",
    )

    _add_heading(document, "5. Next Steps", 1)
    _add_paragraph(
        document,
        "Re-run at the literal spec budget (1000 SA iterations, GA population=50 x 40 "
        "generations) now that the reduced-budget run confirms the dual-constraint protocol "
        "works on both tracks -- the full budget may let Simulated Annealing also reach "
        "feasibility on Model 1, and would tighten Model 1's GA worst-case-selector gap.",
    )
    _add_paragraph(
        document,
        f"Score the in-loop hardness signal against more than ANOVA alone (as flagged in "
        f"Report 4.1) -- Model 1's GA still exceeds {THRESHOLD:.2f} for a non-ANOVA selector "
        f"on {model1_facts.get('ga_worst_exceed', '0')} of {model1_facts.get('ga_worst_total', '3')} seeds.",
    )
    _add_paragraph(
        document,
        "Investigate why Model 1's spiked/latent-factor structure resists hardening more than "
        "Model 3's plain linear structure -- e.g. sweep n_spikes vs. n_active_features to see "
        "whether reducing spike multiplicity (more spikes than active features currently "
        "share the same 5-dimensional support) changes the gap.",
    )
    _add_paragraph(
        document,
        "Speed up the per-candidate evaluation cost (currently ~5-7s per SA/GA candidate at "
        "P=5000, dominated by the ExtraTrees(n_estimators=100, max_depth=3) fit on auc_all) "
        "-- e.g. fewer estimators, or a cheaper full-feature hardness proxy -- so the literal "
        "iteration budget becomes tractable within a single session rather than requiring "
        "hours of background execution.",
    )

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_path))

    print("Saved Report 4.2:")
    print(f"- docx: {docx_path}")
    print(f"- markdown: {markdown_path}")


if __name__ == "__main__":
    main()
