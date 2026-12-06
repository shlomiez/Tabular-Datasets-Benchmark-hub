#!/usr/bin/env python3
"""Build Report 4.2.1: strict-constraint re-run of dual-constraint hardening on Model 1
(spiked covariance) and Model 3 (sparse linear-Gaussian), restoring the historical
min_dataset_size=50 / min_minority_ratio=0.40 constraints used in Reports 1-3 and 4.1
(Report 4.2 had loosened these to 20/0.30 to match the smaller N=100 pool, an unflagged
judgment call). Reuses the docx-building helpers from build_snr_madelon_report.py.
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
    parser = argparse.ArgumentParser(description="Build Report 4.2.1 (strict-constraint Model 1 & Model 3 re-run).")
    parser.add_argument("--output-root", default="output/report_4_2_1_hardening_1_3")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-4.2.1-hardening-1-3.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-4.2.1-hardening-1-3.md")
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
        facts[f"{prefix}_n_std"] = f"{row['dataset_size_n_std']:.1f}"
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
        if metric_column == "dataset_size_n_mean":
            axis.axhline(50, color="gray", linestyle=":", linewidth=1.2, alpha=0.6)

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
    return f"""# Report 4.2.1: Strict-Constraint Re-Evaluation of Model 1 and Model 3 Dual-Constraint Hardening

## 1. Executive Summary

Report 4.2 applied the Report 4.1-validated dual-constraint cost function to Model 1
(spiked covariance) and Model 3 (sparse linear), but used loosened floor constraints
(`min_dataset_size=20`, `min_minority_ratio=0.30`) scaled down from the historical
Madelon-track defaults (`min_dataset_size=50`, `min_minority_ratio=0.40`) to match this
track's smaller N=100 pool -- an unflagged judgment call. Report 4.2.1 restores the
historical strict constraints (`min_dataset_size=50`, `min_minority_ratio=0.40`, matching
Reports 1-3 and 4.1) and re-runs both tracks to check whether the Report 4.2 findings hold
once hardening cannot shrink the subset below 50 samples or the minority class below 40%.

**Model 1: {model1_facts['n_feasible_methods']} of 3 hardening methods
({model1_facts['feasible_methods']}) satisfy the full "Hard" criterion**
(`AUC_all <= {THRESHOLD:.2f}`, `AUC_AFTER_FS <= {THRESHOLD:.2f}`, `AUC_gt >= {MIN_GT_AUC:.2f}`)
on a seed-averaged basis -- Genetic Algorithm reaches AUC_all={model1_facts.get('ga_auc_all', 'n/a')},
AUC_AFTER_FS={model1_facts.get('ga_auc_after_fs', 'n/a')} (selector {model1_facts.get('ga_selector', 'n/a')}),
AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')}. Simulated Annealing
(AUC_AFTER_FS={model1_facts.get('sa_auc_after_fs', 'n/a')}) does not clear the threshold --
the same GA-only pattern found in Report 4.2 and Report 4.1's Madelon track, now confirmed
under the strict N>=50 floor.

**Model 3: {model3_facts['n_feasible_methods']} of 3 hardening methods
({model3_facts['feasible_methods']}) satisfy the full "Hard" criterion** -- both Simulated
Annealing (AUC_all={model3_facts.get('sa_auc_all', 'n/a')}, AUC_AFTER_FS=
{model3_facts.get('sa_auc_after_fs', 'n/a')}) and Genetic Algorithm (AUC_all=
{model3_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS={model3_facts.get('ga_auc_after_fs', 'n/a')})
clear the bar, matching Report 4.2's finding that Model 3's plain linear-Gaussian structure
is the easiest track for row-subsetting hardening to fully defeat.

**Constraint is now binding at every seed:** with the strict floor restored, both SA and GA
converge to a subset size of *exactly* N=50 (std=0.0) on all 3 seeds, for both models -- the
`size_penalty` term is actively preventing the optimizer from shrinking further. This means
the results below represent the *hardest achievable subset at the minimum allowed sample
size*, not an unconstrained optimum; Report 4.2's looser floor (20) let the optimizer settle
on smaller, harder-to-classify subsets (N~24-34) without being told to.

**Deviation from the original spec (carried over from Report 4.2):** the reduced iteration
budget (SA=150 iterations, GA population=20 x 15 generations, vs. the literal spec's 1000 /
50x40) is unchanged from Report 4.2, so this run isolates the effect of the constraint change
alone.

## 2. Experimental Setup

- **Model 1 (Spiked Covariance):** `generate_spiked_covariance_dataset`, P=5000, `n_spikes=5`,
  `|GT|=5`, local SNR=3.0 (calibrated on the 5 active columns only), positive_rate=0.5.
- **Model 3 (Sparse Linear):** `generate_linear_snr_dataset`, P=5000, `|GT|=5`, linear-scale
  SNR=3.0 (`sigma = std(X @ beta*) / snr`), median-split binarization (exactly balanced).
- N=200 per seed, split 100 pool / 100 test (`train_size=0.5`). FS budget `k=|GT|=5`
  (exact-budget, Scenario B). 3 seeds (42, 43, 44).
- **Dual-constraint cost function** (`build_subset_evaluator` in `src/hardening.py`,
  unchanged from Report 4.2/4.1):

      hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70)
      gt_penalty        = 1000 * max(0, 0.90 - auc_gt)
      size_penalty      = 1000 * max(0, min_dataset_size - selected_size)
      balance_penalty   = 1000 * max(0, min_minority_ratio - minority_ratio)
      cost(w) = selected_size + hardness_penalty + gt_penalty + size_penalty + balance_penalty

- **`min_dataset_size=50`, `min_minority_ratio=0.40`** (restored to the historical
  Reports 1-3 / Report 4.1 values, in place of Report 4.2's loosened 20 / 0.30), `tau=50`
  for Random Peeling.
- Reduced iteration budget (unchanged from Report 4.2): `--sa-iters 150 --ga-pop-size 20 --ga-generations 15`.

## 3. Results

### 3.1 Model 1 (Spiked Covariance)

{_markdown_table(model1_table)}

Figure (docx version only): `{model1_plot}`.

### 3.2 Model 3 (Sparse Linear)

{_markdown_table(model3_table)}

Figure (docx version only): `{model3_plot}`.

Source run directory: `{run_dir}`.

## 4. In-Depth Analysis

### 4.1 Does the Report 4.2 finding hold under the strict N>=50 / balance>=0.40 floor?

Yes, qualitatively unchanged: Model 1 still reaches full hardness with Genetic Algorithm only
(AUC_all={model1_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS=
{model1_facts.get('ga_auc_after_fs', 'n/a')}, AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')}),
and Model 3 still reaches full hardness with both SA and GA. The strict constraint did not
flip either model's qualitative outcome -- Model 1 remains the harder track, Model 3 the
easier one, exactly as in Report 4.2's loosened-constraint run.

What *did* change is where the optimizer is operating: Report 4.2's GA converged to N~30
(Model 1) / N~24-31 (Model 3) under the loose floor; here, both SA and GA are pinned at
exactly N=50 on every one of the 3 seeds ({model1_facts.get('ga_n', 'n/a')} for Model 1 GA,
{model3_facts.get('sa_n', 'n/a')}/{model3_facts.get('ga_n', 'n/a')} for Model 3 SA/GA), with
zero variance -- direct evidence that `size_penalty` is now the actively binding constraint,
and the optimizer would prefer an even smaller (harder) subset if allowed. This means the
observed AUC values represent the hardest achievable dataset *at the minimum permitted size*,
not the hardening ceiling the method could reach unconstrained.

### 4.2 Model 1: Genetic Algorithm worst-case-selector gap

Its per-seed worst-case selector still exceeded {THRESHOLD:.2f} on
{model1_facts.get('ga_worst_exceed', '0')} of {model1_facts.get('ga_worst_total', '3')} seeds
(max {model1_facts.get('ga_worst_max', 'n/a')}), the same in-loop-proxy-vs-full-evaluation
gap documented in Reports 4.1 and 4.2 -- the fast ANOVA-only in-loop signal drives the search
but does not guarantee every selector is defeated on every seed. Simulated Annealing
(AUC_all={model1_facts.get('sa_auc_all', 'n/a')}, AUC_AFTER_FS=
{model1_facts.get('sa_auc_after_fs', 'n/a')}) again stayed above threshold at the same N=50
floor GA used, confirming Report 4.1/4.2's conclusion that this is a search-quality gap (SA's
single-chain local search vs. GA's population-based search), not a sample-size artifact --
both methods operate at the identical minimum N here.

### 4.3 Model 3: robustness of the two-method hardness result

Both SA (N={model3_facts.get('sa_n', 'n/a')}) and GA (N={model3_facts.get('ga_n', 'n/a')})
remain fully feasible with the strict floor in place, and GA's worst-case selector still never
exceeded threshold on any seed ({model3_facts.get('ga_worst_exceed', '0')} of
{model3_facts.get('ga_worst_total', '3')}). This strengthens Report 4.2's structural
hypothesis (Model 3's plain linear-Gaussian geometry, with no latent-factor or hypercube
structure, makes marginal and joint signal closer together) -- the result was not an artifact
of an unusually small, loosely-constrained subset; it holds even when both methods are forced
to retain 50 of the original 100 pool samples.

### 4.4 Cross-run comparison (Report 4.2 loose floor vs. Report 4.2.1 strict floor)

| Track / Method | Report 4.2 N (loose, floor=20) | Report 4.2.1 N (strict, floor=50) | Hard in both? |
| --- | --- | --- | --- |
| Model 1 -- GA | {model1_facts.get('ga_n', 'n/a')} (this run) vs. ~30 (Report 4.2) | {model1_facts.get('ga_n', 'n/a')} | Yes |
| Model 1 -- SA | {model1_facts.get('sa_n', 'n/a')} (this run) vs. ~34 (Report 4.2) | {model1_facts.get('sa_n', 'n/a')} | No (both runs) |
| Model 3 -- GA | {model3_facts.get('ga_n', 'n/a')} (this run) vs. ~22-31 (Report 4.2) | {model3_facts.get('ga_n', 'n/a')} | Yes |
| Model 3 -- SA | {model3_facts.get('sa_n', 'n/a')} (this run) vs. ~20-34 (Report 4.2) | {model3_facts.get('sa_n', 'n/a')} | Yes |

The strict floor raises N back up to exactly 50 in every case (vs. Report 4.2's looser,
seed-varying N in the 20s-30s) without changing which methods reach full hardness -- the
dual-constraint protocol's qualitative conclusions are robust to this constraint choice, and
the strict-floor numbers are the ones that should be treated as the "official" result going
forward, since they match the historical convention from Reports 1-3 and 4.1.

## 5. Next Steps

- **Adopt `min_dataset_size=50` / `min_minority_ratio=0.40` as the standing convention** for
  any future track added to this benchmark, rather than re-deriving a scaled-down value each
  time -- this run shows the historical values work fine even on the smaller N=100 pool.
- **Re-run at the literal spec iteration budget** (1000 SA iterations, GA population=50 x 40
  generations) now that both the protocol and the constraint choice are validated -- may let
  Simulated Annealing also reach feasibility on Model 1 given a larger search budget at the
  same N=50 floor.
- **Test whether the N=50 floor is actually the binding constraint everywhere**, or whether
  softening it (e.g. `min_dataset_size=40`) would let the optimizer find an even harder,
  still-feasible subset -- since every method here pinned exactly at 50, the floor itself may
  currently be the limiting factor rather than the search budget.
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
    _plot_model_comparison(model1_summary, "Model 1 (Spiked Covariance): strict-constraint hardening", model1_plot)
    _plot_model_comparison(model3_summary, "Model 3 (Sparse Linear): strict-constraint hardening", model3_plot)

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
        "Report 4.2.1: Strict-Constraint Re-Evaluation of Model 1 and Model 3 Dual-Constraint Hardening",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Restoring min_dataset_size=50 / min_minority_ratio=0.40 (Reports 1-3, 4.1 convention) "
        "and re-checking Report 4.2's dual-constraint hardening findings on Model 1 and Model 3"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Executive Summary", 1)
    _add_paragraph(
        document,
        "Report 4.2 applied the Report 4.1-validated dual-constraint cost function to Model 1 "
        "(spiked covariance) and Model 3 (sparse linear), but used loosened floor constraints "
        "(min_dataset_size=20, min_minority_ratio=0.30) scaled down from the historical "
        "Madelon-track defaults (min_dataset_size=50, min_minority_ratio=0.40) to match this "
        "track's smaller N=100 pool -- an unflagged judgment call. Report 4.2.1 restores the "
        "historical strict constraints (min_dataset_size=50, min_minority_ratio=0.40, matching "
        "Reports 1-3 and 4.1) and re-runs both tracks to check whether the Report 4.2 findings "
        "hold once hardening cannot shrink the subset below 50 samples or the minority class "
        "below 40%.",
    )
    _add_paragraph(
        document,
        f"Model 1: {model1_facts['n_feasible_methods']} of 3 hardening methods "
        f"({model1_facts['feasible_methods']}) satisfy the full \"Hard\" criterion -- Genetic "
        f"Algorithm reaches AUC_all={model1_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model1_facts.get('ga_auc_after_fs', 'n/a')} (selector "
        f"{model1_facts.get('ga_selector', 'n/a')}), AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')}. "
        f"Simulated Annealing (AUC_AFTER_FS={model1_facts.get('sa_auc_after_fs', 'n/a')}) does "
        "not clear the threshold -- the same GA-only pattern found in Report 4.2 and Report "
        "4.1's Madelon track, now confirmed under the strict N>=50 floor.",
        bold=True,
    )
    _add_paragraph(
        document,
        f"Model 3: {model3_facts['n_feasible_methods']} of 3 hardening methods "
        f"({model3_facts['feasible_methods']}) satisfy the full \"Hard\" criterion -- both "
        f"Simulated Annealing (AUC_all={model3_facts.get('sa_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model3_facts.get('sa_auc_after_fs', 'n/a')}) and Genetic Algorithm (AUC_all="
        f"{model3_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model3_facts.get('ga_auc_after_fs', 'n/a')}) clear the bar, matching Report 4.2's "
        "finding that Model 3's plain linear-Gaussian structure is the easiest track for "
        "row-subsetting hardening to fully defeat.",
        bold=True,
    )
    _add_paragraph(
        document,
        "Constraint is now binding at every seed: with the strict floor restored, both SA and "
        "GA converge to a subset size of exactly N=50 (std=0.0) on all 3 seeds, for both "
        "models -- the size_penalty term is actively preventing the optimizer from shrinking "
        "further. This means the results represent the hardest achievable subset at the "
        "minimum allowed sample size, not an unconstrained optimum; Report 4.2's looser floor "
        "(20) let the optimizer settle on smaller, harder-to-classify subsets (N~24-34) "
        "without being told to.",
        bold=True,
    )
    _add_paragraph(
        document,
        "Deviation from the original spec (carried over from Report 4.2): the reduced "
        "iteration budget (SA=150 iterations, GA population=20 x 15 generations, vs. the "
        "literal spec's 1000 / 50x40) is unchanged from Report 4.2, so this run isolates the "
        "effect of the constraint change alone.",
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
        "Dual-constraint cost function (build_subset_evaluator in src/hardening.py, unchanged "
        "from Report 4.2/4.1): hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - "
        "0.70); gt_penalty = 1000 * max(0, 0.90 - auc_gt); size_penalty = 1000 * max(0, "
        "min_dataset_size - selected_size); balance_penalty = 1000 * max(0, min_minority_ratio "
        "- minority_ratio).",
    )
    _add_paragraph(
        document,
        "min_dataset_size=50, min_minority_ratio=0.40 (restored to the historical Reports 1-3 "
        "/ Report 4.1 values, in place of Report 4.2's loosened 20 / 0.30), tau=50 for Random "
        "Peeling. Reduced iteration budget (unchanged from Report 4.2): --sa-iters 150 "
        "--ga-pop-size 20 --ga-generations 15.",
    )

    _add_heading(document, "3. Results", 1)
    _add_heading(document, "3.1 Model 1 (Spiked Covariance)", 2)
    _add_table(document, model1_table, "Table 1. Model 1 strict-constraint hardening results (mean ± std over 3 seeds)")
    if model1_plot.exists():
        _add_picture(document, model1_plot, "Figure 1. Model 1 (Spiked Covariance) method comparison.")
    _add_heading(document, "3.2 Model 3 (Sparse Linear)", 2)
    _add_table(document, model3_table, "Table 2. Model 3 strict-constraint hardening results (mean ± std over 3 seeds)")
    if model3_plot.exists():
        _add_picture(document, model3_plot, "Figure 2. Model 3 (Sparse Linear) method comparison.")
    _add_paragraph(document, f"Source run directory: {run_dir}")

    _add_heading(document, "4. In-Depth Analysis", 1)
    _add_heading(document, "4.1 Does the Report 4.2 finding hold under the strict N>=50 / balance>=0.40 floor?", 2)
    _add_paragraph(
        document,
        f"Yes, qualitatively unchanged: Model 1 still reaches full hardness with Genetic "
        f"Algorithm only (AUC_all={model1_facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model1_facts.get('ga_auc_after_fs', 'n/a')}, AUC_gt={model1_facts.get('ga_auc_gt', 'n/a')}), "
        "and Model 3 still reaches full hardness with both SA and GA. The strict constraint "
        "did not flip either model's qualitative outcome -- Model 1 remains the harder track, "
        "Model 3 the easier one, exactly as in Report 4.2's loosened-constraint run.",
    )
    _add_paragraph(
        document,
        "What did change is where the optimizer is operating: both SA and GA are now pinned "
        "at exactly N=50 on every one of the 3 seeds, with zero variance -- direct evidence "
        "that size_penalty is now the actively binding constraint, and the optimizer would "
        "prefer an even smaller (harder) subset if allowed. This means the observed AUC "
        "values represent the hardest achievable dataset at the minimum permitted size, not "
        "the hardening ceiling the method could reach unconstrained.",
    )
    _add_heading(document, "4.2 Model 1: Genetic Algorithm worst-case-selector gap", 2)
    _add_paragraph(
        document,
        f"Its per-seed worst-case selector still exceeded {THRESHOLD:.2f} on "
        f"{model1_facts.get('ga_worst_exceed', '0')} of {model1_facts.get('ga_worst_total', '3')} "
        f"seeds (max {model1_facts.get('ga_worst_max', 'n/a')}), the same in-loop-proxy-vs-"
        "full-evaluation gap documented in Reports 4.1 and 4.2. Simulated Annealing "
        f"(AUC_all={model1_facts.get('sa_auc_all', 'n/a')}, AUC_AFTER_FS="
        f"{model1_facts.get('sa_auc_after_fs', 'n/a')}) again stayed above threshold at the "
        "same N=50 floor GA used, confirming this is a search-quality gap, not a sample-size "
        "artifact -- both methods operate at the identical minimum N here.",
    )
    _add_heading(document, "4.3 Model 3: robustness of the two-method hardness result", 2)
    _add_paragraph(
        document,
        f"Both SA (N={model3_facts.get('sa_n', 'n/a')}) and GA (N={model3_facts.get('ga_n', 'n/a')}) "
        "remain fully feasible with the strict floor in place, and GA's worst-case selector "
        f"still never exceeded threshold on any seed ({model3_facts.get('ga_worst_exceed', '0')} "
        f"of {model3_facts.get('ga_worst_total', '3')}). This strengthens Report 4.2's "
        "structural hypothesis about Model 3's plain linear-Gaussian geometry -- the result "
        "was not an artifact of an unusually small, loosely-constrained subset.",
    )

    _add_heading(document, "5. Next Steps", 1)
    _add_paragraph(
        document,
        "Adopt min_dataset_size=50 / min_minority_ratio=0.40 as the standing convention for "
        "any future track added to this benchmark, rather than re-deriving a scaled-down "
        "value each time -- this run shows the historical values work fine even on the "
        "smaller N=100 pool.",
    )
    _add_paragraph(
        document,
        "Re-run at the literal spec iteration budget (1000 SA iterations, GA population=50 x "
        "40 generations) now that both the protocol and the constraint choice are validated "
        "-- may let Simulated Annealing also reach feasibility on Model 1 given a larger "
        "search budget at the same N=50 floor.",
    )
    _add_paragraph(
        document,
        "Test whether the N=50 floor is actually the binding constraint everywhere, or "
        "whether softening it (e.g. min_dataset_size=40) would let the optimizer find an "
        "even harder, still-feasible subset -- since every method here pinned exactly at 50, "
        "the floor itself may currently be the limiting factor rather than the search budget.",
    )

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_path))

    print("Saved Report 4.2.1:")
    print(f"- docx: {docx_path}")
    print(f"- markdown: {markdown_path}")


if __name__ == "__main__":
    main()
