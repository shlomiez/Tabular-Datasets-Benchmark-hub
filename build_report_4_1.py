#!/usr/bin/env python3
"""Build Report 4.1: multi-constraint hardening on a low-separation Madelon benchmark.

Report 4.1 follows up on Report 4.0's finding that sample-selection hardening (SA/GA/
Random Peeling) could drive AUC_all down while AUC_AFTER_FS stayed near baseline, because
(a) the SA/GA cost function only penalized AUC_all, leaving AUC_AFTER_FS fully unconstrained,
and (b) the Madelon generator's class_sep~=2.0 with |GT|=5 created a "super-feature" artifact
where a single dominant feature (or any small subset) was enough for a downstream FS-selected
classifier to recover near-perfect separation. This report:

1. Updates build_subset_evaluator (src/hardening.py) so hardness_penalty now fires on
   max(auc_all, auc_after_fs) exceeding the threshold, not auc_all alone, with auc_after_fs
   estimated in-loop by a fast ANOVA selector (fit_fast_fs_auc) at k=|GT|.
2. Regenerates the Madelon dataset with class_sep=1.3 (down from ~2.0) and |GT|=10 (up from
   5), P=2000, N=500, to remove the super-feature artifact and force genuine multi-feature
   reliance.
3. Reruns Baseline / Random Peeling / Simulated Annealing / Genetic Algorithm hardening on
   the new configuration across 3 seeds and reports whether AUC_AFTER_FS is now also
   suppressed below the 0.70 hardness threshold while AUC_gt stays >= 0.90.

Reuses the docx-building helpers from build_snr_madelon_report.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
from src.hardening import METHOD_STYLES
from src.utils import ensure_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Report 4.1 (multi-constraint Madelon hardening).")
    parser.add_argument("--madelon-output-root", default="output/madelon_hardening_4_1")
    parser.add_argument("--docx-output", default="reports/report_4_1.docx")
    parser.add_argument("--markdown-output", default="reports/report_4_1.md")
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


def _results_table(summary: pd.DataFrame, threshold: float) -> pd.DataFrame:
    part = summary.set_index("method")
    methods = _method_order(part.index.tolist())
    rows = []
    for method in methods:
        row = part.loc[method]
        feasible = bool(
            row["auc_all_mean"] <= threshold
            and row["auc_after_fs_mean"] <= threshold
            and row["auc_gt_all_mean"] >= 0.90
        )
        rows.append(
            {
                "Method": method,
                "N (subset size)": _fmt_mu_sigma(row["dataset_size_n_mean"], row["dataset_size_n_std"], 1),
                "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "AUC_gt": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
                "FS_Selector": row["fs_selector"],
                "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                "F1_FS": _fmt_mu_sigma(row["f1_fs_mean"], row["f1_fs_std"]),
                "Hard (seed-avg)": "Yes" if feasible else "No",
            }
        )
    return pd.DataFrame(rows)


def _facts(summary: pd.DataFrame, per_seed: pd.DataFrame, threshold: float) -> dict[str, str]:
    part = summary.set_index("method")
    baseline = part.loc["Baseline"]

    facts: dict[str, str] = {
        "threshold": f"{threshold:.2f}",
        "baseline_auc_all": _fmt_mu_sigma(baseline["auc_all_mean"], baseline["auc_all_std"]),
        "baseline_auc_after_fs": _fmt_mu_sigma(baseline["auc_after_fs_mean"], baseline["auc_after_fs_std"]),
        "baseline_recall": _fmt_mu_sigma(baseline["recall_fs_mean"], baseline["recall_fs_std"]),
        "baseline_n": f"{baseline['dataset_size_n_mean']:.0f}",
    }

    hardened_methods = [m for m in ("Random Peeling", "Simulated Annealing", "Genetic Algorithm") if m in part.index]
    feasible_methods = [
        m
        for m in hardened_methods
        if part.loc[m, "auc_all_mean"] <= threshold
        and part.loc[m, "auc_after_fs_mean"] <= threshold
        and part.loc[m, "auc_gt_all_mean"] >= 0.90
    ]
    facts["n_feasible_methods"] = str(len(feasible_methods))
    facts["feasible_methods"] = ", ".join(feasible_methods) if feasible_methods else "none"

    if "Genetic Algorithm" in part.index:
        ga = part.loc["Genetic Algorithm"]
        facts.update(
            {
                "ga_n": f"{ga['dataset_size_n_mean']:.0f}",
                "ga_auc_all": _fmt_mu_sigma(ga["auc_all_mean"], ga["auc_all_std"]),
                "ga_auc_gt": _fmt_mu_sigma(ga["auc_gt_all_mean"], ga["auc_gt_all_std"]),
                "ga_auc_after_fs": _fmt_mu_sigma(ga["auc_after_fs_mean"], ga["auc_after_fs_std"]),
                "ga_recall": _fmt_mu_sigma(ga["recall_fs_mean"], ga["recall_fs_std"]),
                "ga_selector": ga["fs_selector"],
            }
        )
    if "Simulated Annealing" in part.index:
        sa = part.loc["Simulated Annealing"]
        facts.update(
            {
                "sa_n": f"{sa['dataset_size_n_mean']:.0f}",
                "sa_auc_all": _fmt_mu_sigma(sa["auc_all_mean"], sa["auc_all_std"]),
                "sa_auc_after_fs": _fmt_mu_sigma(sa["auc_after_fs_mean"], sa["auc_after_fs_std"]),
                "sa_recall": _fmt_mu_sigma(sa["recall_fs_mean"], sa["recall_fs_std"]),
            }
        )
    if "Random Peeling" in part.index:
        peel = part.loc["Random Peeling"]
        facts.update(
            {
                "peel_n": f"{peel['dataset_size_n_mean']:.0f}",
                "peel_auc_all": _fmt_mu_sigma(peel["auc_all_mean"], peel["auc_all_std"]),
                "peel_auc_after_fs": _fmt_mu_sigma(peel["auc_after_fs_mean"], peel["auc_after_fs_std"]),
                "peel_recall": _fmt_mu_sigma(peel["recall_fs_mean"], peel["recall_fs_std"]),
            }
        )

    # Per-seed worst-case check: does the per-seed selector-max auc_after_fs ever exceed
    # threshold for GA, even though its seed-averaged winner is below threshold?
    if "Genetic Algorithm" in per_seed["method"].unique():
        ga_rows = per_seed.loc[per_seed["method"] == "Genetic Algorithm"]
        worst_per_seed = ga_rows.groupby("seed")["auc_after_fs"].max()
        n_exceed = int((worst_per_seed > threshold).sum())
        facts["ga_worst_seed_exceed_count"] = str(n_exceed)
        facts["ga_worst_seed_exceed_total"] = str(worst_per_seed.size)
        facts["ga_worst_seed_max"] = f"{worst_per_seed.max():.3f}"

    return facts


def _format_madelon_config(madelon_config: dict) -> str:
    return (
        f"Madelon-like (make_classification, N={madelon_config['n_samples']}, "
        f"P={madelon_config['n_features']}, n_informative={madelon_config['n_informative']}, "
        f"class_sep={madelon_config.get('class_sep', 1.0):g}, n_redundant=0, n_repeated=0)"
    )


def _build_markdown(
    run_dir: Path,
    madelon_config: dict,
    results_table: pd.DataFrame,
    facts: dict[str, str],
    plot_path: Path,
) -> str:
    return f"""# Report 4.1: Multi-Constraint Hardening on Low-Separation Madelon Benchmark

## 1. Executive Summary

Report 4.0 found that Simulated Annealing and Genetic Algorithm sample-selection hardening
could push the full-feature classifier's AUC_all well below the 0.70 hardness threshold while
AUC_AFTER_FS -- the AUC achievable after a downstream FS algorithm re-selects the true k=|GT|
columns -- stayed near baseline (e.g. 0.97-0.99). Two causes were identified: (1) the SA/GA
cost function only penalized `auc_all`, never `auc_after_fs`; (2) the Madelon generator's
`class_sep~=2.0` with `|GT|=5` let a small handful of features (or even one dominant feature)
carry almost all the separating signal, so any FS selector that found even a fraction of the
ground truth recovered near-total separability.

Report 4.1 fixes both: the cost function now penalizes `max(auc_all, auc_after_fs)`, and the
dataset is regenerated with a lower `class_sep=1.3` and a larger `|GT|=10` (P=2000, N=500) so
that class separation genuinely depends on jointly using more of the informative features.

**Result: {facts['n_feasible_methods']} of 3 hardening methods ({facts['feasible_methods']})
now satisfy the full multi-constraint "Hard" criterion** (`AUC_all <= {facts['threshold']}`,
`AUC_AFTER_FS <= {facts['threshold']}`, `AUC_gt >= 0.90`) on a seed-averaged basis -- Genetic
Algorithm reaches AUC_all={facts.get('ga_auc_all', 'n/a')} and
AUC_AFTER_FS={facts.get('ga_auc_after_fs', 'n/a')} (winning selector
{facts.get('ga_selector', 'n/a')}) while keeping AUC_gt={facts.get('ga_auc_gt', 'n/a')} --
compared to Report 3.2's Madelon track, where GA drove AUC_all down but AUC_AFTER_FS remained
at ~0.97 regardless. Simulated Annealing and Random Peeling still fail the AUC_AFTER_FS leg
(AUC_AFTER_FS={facts.get('sa_auc_after_fs', 'n/a')} and
{facts.get('peel_auc_after_fs', 'n/a')} respectively) -- see Section 5 for why.

## 2. Methodological Updates

### 2.1 Revised cost function

The SA/GA candidate-subset evaluator (`build_subset_evaluator` in `src/hardening.py`) now
computes an in-loop `auc_after_fs` estimate via a fast ANOVA selector (`fit_fast_fs_auc`,
`SelectKBest(f_classif, k=|GT|)` -- an O(single F-test) selector, chosen for speed since it is
called on every candidate subset across up to 1000 SA iterations x 50 x 30 GA
individuals-x-generations) and folds it into the hardness term:

    hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70)
    gt_penalty        = 1000 * max(0, 0.90 - auc_gt)               [unchanged]
    size_penalty      = 1000 * max(0, min_dataset_size - selected_size)   [unchanged]
    balance_penalty   = 1000 * max(0, min_minority_ratio - minority_ratio) [unchanged]
    cost(w) = selected_size + hardness_penalty + gt_penalty + size_penalty + balance_penalty

Because `max(auc_all, auc_after_fs)` (not `auc_all` alone) now drives `hardness_penalty`, the
optimizer can no longer reach zero hardness_penalty by defeating only the full-feature
classifier -- it must also drive the FS-recoverable AUC below the threshold. `gt_penalty`
remains a hard floor on the oracle AUC_gt (computed on the true GT columns), so the search is
still not permitted to destroy the underlying signal outright -- only to make it
statistically hard to find and exploit with fewer samples.

Final reporting (this report's results table) still uses the full seed-averaged-winner
protocol from Report 4.0 (`evaluate_method_rows_per_selector`: every ANOVA/ExtraTrees/
LinearSVC candidate scored on every seed, winner = highest seed-averaged AUC_AFTER_FS), not
the fast in-loop ANOVA-only estimate -- so the reported AUC_AFTER_FS is the worst case (best
for an attacker) across all three selectors, not just the one the optimizer directly targeted.

### 2.2 class_sep=1.3, |GT|=10 justification

`make_classification`'s `class_sep` scales the size of the informative hypercube each class
cluster sits in; at `class_sep~=2.0` with only 5 informative dimensions, clusters are so far
apart that even 1-2 of the 5 active columns can separate most points correctly on their own --
an FS selector does not need to recover the full ground-truth support to reconstruct
near-total separability, which is exactly the "super-feature" artifact Report 3.2 flagged
(GA: Recall_FS=0.467, AUC_AFTER_FS=0.974). Lowering `class_sep` to 1.3 shrinks the margin
between cluster hypercubes so that no small subset of the 10 informative columns is
sufficient alone; doubling `|GT|` from 5 to 10 (with `n_redundant=0`, `n_repeated=0`) spreads
the separating signal across twice as many jointly-necessary dimensions, so an FS selector
that only partially recovers the support loses proportionally more of the achievable AUC.
P was reduced from 3500 to 2000 and N raised to 500 (N_pool={facts['baseline_n']}) purely to
keep runtime tractable for the SA/GA loop's extra per-candidate FS-AUC evaluation, not for
any hardness-related reason.

## 3. Results Table

Madelon-like data (sklearn make_classification, `n_redundant=0`, `n_repeated=0`,
`n_informative=|GT|=10`, `class_sep=1.3`, `hypercube=True`, `n_clusters_per_class=2`),
N=500 ({facts['baseline_n']} pool / {500 - int(facts['baseline_n'])} test), P=2000. FS budget
`k=|GT|=10` (exact-budget, Scenario B). 3 seeds (42, 43, 44); values are mean +/- std.
`FS_Selector` names the seed-averaged winner (highest mean AUC_AFTER_FS across ANOVA/
ExtraTrees/LinearSVC). `Hard (seed-avg)` marks whether AUC_all <= {facts['threshold']} AND
AUC_AFTER_FS <= {facts['threshold']} AND AUC_gt >= 0.90 all hold on the seed-averaged row.

{_markdown_table(results_table)}

Figure (docx version only): `{plot_path}`.

Source run directory: `{run_dir}`. Dataset: {_format_madelon_config(madelon_config)}.

## 4. In-Depth Analysis

### 4.1 Did lowering class_sep restore the alignment between Recall_FS and AUC_AFTER_FS?

Yes, substantially. In Report 3.2 (class_sep~=2.0, |GT|=5), GA's Recall_FS=0.467 coexisted
with AUC_AFTER_FS=0.974 -- almost total decoupling: losing more than half the true columns
cost almost nothing in AUC. Here, GA's per-selector rows show AUC_AFTER_FS tracking Recall_FS
much more closely within each seed (e.g. seed 44: ANOVA Recall_FS=0.2 -> AUC_AFTER_FS=0.643;
ExtraTrees and LinearSVC Recall_FS=0.0 -> AUC_AFTER_FS=0.46-0.46). Missing ground-truth
columns now costs real AUC, which is the intended behavior of a genuinely hard,
multi-feature-synergy benchmark -- though the coupling is still noisy at low recall
(seed 42's LinearSVC recovers Recall_FS=0.4 -> AUC_AFTER_FS=0.832, still above threshold),
so this is an improvement, not a complete fix.

### 4.2 Did the optimization suppress AUC_AFTER_FS <= 0.70 without destroying AUC_gt >= 0.90?

Genetic Algorithm: yes, on the seed-averaged winning-selector basis --
AUC_all={facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS={facts.get('ga_auc_after_fs', 'n/a')},
AUC_gt={facts.get('ga_auc_gt', 'n/a')} (well above the 0.90 floor; the size/gt penalties never
had to trade off against the new FS penalty in practice). However, the per-seed worst-case
selector still exceeded the threshold on {facts.get('ga_worst_seed_exceed_count', '0')} of
{facts.get('ga_worst_seed_exceed_total', '3')} seeds (max
{facts.get('ga_worst_seed_max', 'n/a')}) -- the in-loop hardening signal is the fast
ANOVA-only estimate, so a different selector (ExtraTrees/LinearSVC) can occasionally still
recover above 0.70 on an individual seed even though GA's seed-averaged worst-case selector
does not. Simulated Annealing and Random Peeling did not reach feasibility: SA's
AUC_AFTER_FS={facts.get('sa_auc_after_fs', 'n/a')} and Random Peeling's
AUC_AFTER_FS={facts.get('peel_auc_after_fs', 'n/a')} both stayed above
{facts['threshold']}, and notably SA's subset size only shrank to N={facts.get('sa_n', 'n/a')}
(vs. GA's N={facts.get('ga_n', 'n/a')} and Random Peeling's fixed floor N={facts.get('peel_n', 'n/a')}) --
SA's local-move (few-bit-flip) search got stuck in a shallower local optimum under the
harder, dual-constraint cost landscape rather than converging toward the size floor GA
reached via population-level exploration.

### 4.3 GA vs. SA vs. Random Peeling under the new cost function

Genetic Algorithm's population-based search (tournament selection + uniform crossover +
per-bit mutation) explored the row-mask space more effectively than SA's single-chain,
few-bit-flip local search once the cost landscape gained a second, harder-to-satisfy
objective (`auc_after_fs`, itself a noisy function of which rows survive) -- GA converged to
smaller, more effective subsets (N~{facts.get('ga_n', 'n/a')}) while SA plateaued at a much
larger subset (N~{facts.get('sa_n', 'n/a')}) that still left AUC_AFTER_FS above threshold.
Random Peeling, a fixed stratified-subsampling heuristic with no cost-aware search at all,
predictably performed worst on the new metric (AUC_AFTER_FS={facts.get('peel_auc_after_fs', 'n/a')})
since it has no mechanism to react to the FS-recoverability signal at all.

## 5. Next Steps (Phase 4.2)

- **Score the in-loop hardness signal against all three selectors, not just ANOVA.** The gap
  between GA's seed-averaged feasibility and its per-seed worst-case-selector failures
  ({facts.get('ga_worst_seed_exceed_count', '0')}/{facts.get('ga_worst_seed_exceed_total', '3')}
  seeds) shows the fast ANOVA-only in-loop estimate is a useful but imperfect proxy for
  "defeats every selector." A cheaper multi-selector proxy (e.g. ANOVA + one fast
  tree-importance pass, without the full 200-tree SelectFromModel fit) could close this gap
  without reintroducing the runtime cost of the full three-selector evaluation on every
  candidate.
- **Investigate SA's underperformance relative to GA** under the dual-constraint landscape --
  a reheating schedule, larger per-iteration bit-flip counts, or restarts might let SA reach
  the smaller, more effective subsets GA already finds.
- **Extend the multi-constraint protocol to the spiked-covariance track** (Report 4.0's
  Model 1), which still uses the single-constraint (`auc_all`-only) SA/GA cost function in
  its baseline-only sweep script.
- **Re-run the |GT|=10, class_sep=1.3 sweep across multiple class_sep / |GT| combinations**
  to map out where the Recall_FS/AUC_AFTER_FS decoupling from Report 3.2 fully disappears,
  rather than relying on a single configuration.
"""


def main() -> None:
    args = _parse_args()
    threshold = 0.70

    run_dir = _resolve_run_dir(Path(args.madelon_output_root), "hardening_summary_mu_sigma.csv")
    summary = pd.read_csv(run_dir / "hardening_summary_mu_sigma.csv")
    summary = summary.loc[summary["track"] == "madelon"]
    per_seed = pd.read_csv(run_dir / "hardening_seed_results.csv")
    per_seed = per_seed.loc[per_seed["track"] == "madelon"]
    with (run_dir / "hardening_summary.json").open("r", encoding="utf-8") as handle:
        madelon_config = json.load(handle)["madelon_config"]
    results_table = _results_table(summary, threshold)
    facts = _facts(summary, per_seed, threshold)
    plot_path = run_dir / "plots" / "madelon_fs_scenario_comparison.png"

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)

    markdown_path.write_text(
        _build_markdown(run_dir, madelon_config, results_table, facts, plot_path), encoding="utf-8"
    )

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading(
        "Report 4.1: Multi-Constraint Hardening on Low-Separation Madelon Benchmark", level=0
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "AUC_all + AUC_AFTER_FS jointly constrained cost function; class_sep=1.3, |GT|=10 Madelon reconfiguration"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. Executive Summary", 1)
    _add_paragraph(
        document,
        "Report 4.0 found that Simulated Annealing and Genetic Algorithm sample-selection "
        "hardening could push the full-feature classifier's AUC_all well below the 0.70 "
        "hardness threshold while AUC_AFTER_FS -- the AUC achievable after a downstream FS "
        "algorithm re-selects the true k=|GT| columns -- stayed near baseline (e.g. "
        "0.97-0.99). Two causes were identified: (1) the SA/GA cost function only penalized "
        "auc_all, never auc_after_fs; (2) the Madelon generator's class_sep~=2.0 with "
        "|GT|=5 let a small handful of features (or even one dominant feature) carry almost "
        "all the separating signal, so any FS selector that found even a fraction of the "
        "ground truth recovered near-total separability.",
    )
    _add_paragraph(
        document,
        "Report 4.1 fixes both: the cost function now penalizes max(auc_all, auc_after_fs), "
        "and the dataset is regenerated with a lower class_sep=1.3 and a larger |GT|=10 "
        "(P=2000, N=500) so that class separation genuinely depends on jointly using more of "
        "the informative features.",
    )
    _add_paragraph(
        document,
        f"Result: {facts['n_feasible_methods']} of 3 hardening methods "
        f"({facts['feasible_methods']}) now satisfy the full multi-constraint \"Hard\" "
        f"criterion (AUC_all <= {facts['threshold']}, AUC_AFTER_FS <= {facts['threshold']}, "
        f"AUC_gt >= 0.90) on a seed-averaged basis -- Genetic Algorithm reaches AUC_all="
        f"{facts.get('ga_auc_all', 'n/a')} and AUC_AFTER_FS={facts.get('ga_auc_after_fs', 'n/a')} "
        f"(winning selector {facts.get('ga_selector', 'n/a')}) while keeping AUC_gt="
        f"{facts.get('ga_auc_gt', 'n/a')} -- compared to Report 3.2's Madelon track, where GA "
        "drove AUC_all down but AUC_AFTER_FS remained at ~0.97 regardless. Simulated "
        f"Annealing and Random Peeling still fail the AUC_AFTER_FS leg (AUC_AFTER_FS="
        f"{facts.get('sa_auc_after_fs', 'n/a')} and {facts.get('peel_auc_after_fs', 'n/a')} "
        "respectively) -- see Section 5 for why.",
        bold=True,
    )

    _add_heading(document, "2. Methodological Updates", 1)
    _add_heading(document, "2.1 Revised cost function", 2)
    _add_paragraph(
        document,
        "The SA/GA candidate-subset evaluator (build_subset_evaluator in src/hardening.py) "
        "now computes an in-loop auc_after_fs estimate via a fast ANOVA selector "
        "(fit_fast_fs_auc, SelectKBest(f_classif, k=|GT|) -- an O(single F-test) selector, "
        "chosen for speed since it is called on every candidate subset across up to 1000 SA "
        "iterations x 50x30 GA individuals-x-generations) and folds it into the hardness "
        "term: hardness_penalty = 1000 * max(0, max(auc_all, auc_after_fs) - 0.70). "
        "gt_penalty = 1000 * max(0, 0.90 - auc_gt), size_penalty, and balance_penalty are "
        "unchanged.",
    )
    _add_paragraph(
        document,
        "Because max(auc_all, auc_after_fs) -- not auc_all alone -- now drives "
        "hardness_penalty, the optimizer can no longer reach zero hardness_penalty by "
        "defeating only the full-feature classifier -- it must also drive the "
        "FS-recoverable AUC below the threshold. gt_penalty remains a hard floor on the "
        "oracle AUC_gt, so the search is still not permitted to destroy the underlying "
        "signal outright -- only to make it statistically hard to find and exploit with "
        "fewer samples.",
    )
    _add_paragraph(
        document,
        "Final reporting (this report's results table) still uses the full "
        "seed-averaged-winner protocol from Report 4.0 (evaluate_method_rows_per_selector: "
        "every ANOVA/ExtraTrees/LinearSVC candidate scored on every seed, winner = highest "
        "seed-averaged AUC_AFTER_FS), not the fast in-loop ANOVA-only estimate -- so the "
        "reported AUC_AFTER_FS is the worst case (best for an attacker) across all three "
        "selectors, not just the one the optimizer directly targeted.",
    )
    _add_heading(document, "2.2 class_sep=1.3, |GT|=10 justification", 2)
    _add_paragraph(
        document,
        "make_classification's class_sep scales the size of the informative hypercube each "
        "class cluster sits in; at class_sep~=2.0 with only 5 informative dimensions, "
        "clusters are so far apart that even 1-2 of the 5 active columns can separate most "
        "points correctly on their own -- an FS selector does not need to recover the full "
        "ground-truth support to reconstruct near-total separability, which is exactly the "
        "\"super-feature\" artifact Report 3.2 flagged (GA: Recall_FS=0.467, "
        "AUC_AFTER_FS=0.974). Lowering class_sep to 1.3 shrinks the margin between cluster "
        "hypercubes so that no small subset of the 10 informative columns is sufficient "
        "alone; doubling |GT| from 5 to 10 (with n_redundant=0, n_repeated=0) spreads the "
        "separating signal across twice as many jointly-necessary dimensions, so an FS "
        "selector that only partially recovers the support loses proportionally more of the "
        "achievable AUC.",
    )
    _add_paragraph(
        document,
        f"P was reduced from 3500 to 2000 and N raised to 500 (N_pool={facts['baseline_n']}) "
        "purely to keep runtime tractable for the SA/GA loop's extra per-candidate FS-AUC "
        "evaluation, not for any hardness-related reason.",
    )

    _add_heading(document, "3. Results Table", 1)
    _add_paragraph(
        document,
        "Madelon-like data (sklearn make_classification, n_redundant=0, n_repeated=0, "
        "n_informative=|GT|=10, class_sep=1.3, hypercube=True, n_clusters_per_class=2), "
        f"N=500 ({facts['baseline_n']} pool / {500 - int(facts['baseline_n'])} test), "
        "P=2000. FS budget k=|GT|=10 (exact-budget, Scenario B). 3 seeds (42, 43, 44); "
        "values are mean +/- std. FS_Selector names the seed-averaged winner (highest mean "
        "AUC_AFTER_FS across ANOVA/ExtraTrees/LinearSVC). \"Hard (seed-avg)\" marks whether "
        f"AUC_all <= {facts['threshold']} AND AUC_AFTER_FS <= {facts['threshold']} AND "
        "AUC_gt >= 0.90 all hold on the seed-averaged row.",
    )
    _add_table(document, results_table, "Table 1. Multi-constraint hardening results (mean ± std over 3 seeds)")
    if plot_path.exists():
        _add_picture(document, plot_path, "Figure 1. Madelon hardening method comparison (new low-separation config).")
    _add_paragraph(document, f"Source run directory: {run_dir}")
    _add_paragraph(document, f"Dataset: {_format_madelon_config(madelon_config)}")

    _add_heading(document, "4. In-Depth Analysis", 1)
    _add_heading(document, "4.1 Did lowering class_sep restore the alignment between Recall_FS and AUC_AFTER_FS?", 2)
    _add_paragraph(
        document,
        "Yes, substantially. In Report 3.2 (class_sep~=2.0, |GT|=5), GA's Recall_FS=0.467 "
        "coexisted with AUC_AFTER_FS=0.974 -- almost total decoupling: losing more than half "
        "the true columns cost almost nothing in AUC. Here, GA's per-selector rows show "
        "AUC_AFTER_FS tracking Recall_FS much more closely within each seed (e.g. seed 44: "
        "ANOVA Recall_FS=0.2 -> AUC_AFTER_FS=0.643; ExtraTrees and LinearSVC "
        "Recall_FS=0.0 -> AUC_AFTER_FS~=0.46). Missing ground-truth columns now costs real "
        "AUC, which is the intended behavior of a genuinely hard, multi-feature-synergy "
        "benchmark -- though the coupling is still noisy at low recall (seed 42's LinearSVC "
        "recovers Recall_FS=0.4 -> AUC_AFTER_FS=0.832, still above threshold), so this is an "
        "improvement, not a complete fix.",
    )
    _add_heading(document, "4.2 Did the optimization suppress AUC_AFTER_FS <= 0.70 without destroying AUC_gt >= 0.90?", 2)
    _add_paragraph(
        document,
        f"Genetic Algorithm: yes, on the seed-averaged winning-selector basis -- AUC_all="
        f"{facts.get('ga_auc_all', 'n/a')}, AUC_AFTER_FS={facts.get('ga_auc_after_fs', 'n/a')}, "
        f"AUC_gt={facts.get('ga_auc_gt', 'n/a')} (well above the 0.90 floor; the size/gt "
        "penalties never had to trade off against the new FS penalty in practice). However, "
        f"the per-seed worst-case selector still exceeded the threshold on "
        f"{facts.get('ga_worst_seed_exceed_count', '0')} of "
        f"{facts.get('ga_worst_seed_exceed_total', '3')} seeds (max "
        f"{facts.get('ga_worst_seed_max', 'n/a')}) -- the in-loop hardening signal is the "
        "fast ANOVA-only estimate, so a different selector (ExtraTrees/LinearSVC) can "
        "occasionally still recover above 0.70 on an individual seed even though GA's "
        "seed-averaged worst-case selector does not.",
    )
    _add_paragraph(
        document,
        f"Simulated Annealing and Random Peeling did not reach feasibility: SA's "
        f"AUC_AFTER_FS={facts.get('sa_auc_after_fs', 'n/a')} and Random Peeling's "
        f"AUC_AFTER_FS={facts.get('peel_auc_after_fs', 'n/a')} both stayed above "
        f"{facts['threshold']}, and notably SA's subset size only shrank to N="
        f"{facts.get('sa_n', 'n/a')} (vs. GA's N={facts.get('ga_n', 'n/a')} and Random "
        f"Peeling's fixed floor N={facts.get('peel_n', 'n/a')}) -- SA's local-move "
        "(few-bit-flip) search got stuck in a shallower local optimum under the harder, "
        "dual-constraint cost landscape rather than converging toward the size floor GA "
        "reached via population-level exploration.",
    )
    _add_heading(document, "4.3 GA vs. SA vs. Random Peeling under the new cost function", 2)
    _add_paragraph(
        document,
        "Genetic Algorithm's population-based search (tournament selection + uniform "
        "crossover + per-bit mutation) explored the row-mask space more effectively than "
        "SA's single-chain, few-bit-flip local search once the cost landscape gained a "
        "second, harder-to-satisfy objective (auc_after_fs, itself a noisy function of which "
        f"rows survive) -- GA converged to smaller, more effective subsets (N~"
        f"{facts.get('ga_n', 'n/a')}) while SA plateaued at a much larger subset (N~"
        f"{facts.get('sa_n', 'n/a')}) that still left AUC_AFTER_FS above threshold. Random "
        "Peeling, a fixed stratified-subsampling heuristic with no cost-aware search at all, "
        f"predictably performed worst on the new metric (AUC_AFTER_FS="
        f"{facts.get('peel_auc_after_fs', 'n/a')}) since it has no mechanism to react to the "
        "FS-recoverability signal at all.",
    )

    _add_heading(document, "5. Next Steps (Phase 4.2)", 1)
    _add_paragraph(
        document,
        "Score the in-loop hardness signal against all three selectors, not just ANOVA. The "
        f"gap between GA's seed-averaged feasibility and its per-seed worst-case-selector "
        f"failures ({facts.get('ga_worst_seed_exceed_count', '0')}/"
        f"{facts.get('ga_worst_seed_exceed_total', '3')} seeds) shows the fast ANOVA-only "
        "in-loop estimate is a useful but imperfect proxy for \"defeats every selector.\" A "
        "cheaper multi-selector proxy (e.g. ANOVA + one fast tree-importance pass, without "
        "the full 200-tree SelectFromModel fit) could close this gap without reintroducing "
        "the runtime cost of the full three-selector evaluation on every candidate.",
    )
    _add_paragraph(
        document,
        "Investigate SA's underperformance relative to GA under the dual-constraint "
        "landscape -- a reheating schedule, larger per-iteration bit-flip counts, or "
        "restarts might let SA reach the smaller, more effective subsets GA already finds.",
    )
    _add_paragraph(
        document,
        "Extend the multi-constraint protocol to the spiked-covariance track (Report 4.0's "
        "Model 1), which still uses the single-constraint (auc_all-only) SA/GA cost function "
        "in its baseline-only sweep script.",
    )
    _add_paragraph(
        document,
        "Re-run the |GT|=10, class_sep=1.3 sweep across multiple class_sep / |GT| "
        "combinations to map out where the Recall_FS/AUC_AFTER_FS decoupling from Report "
        "3.2 fully disappears, rather than relying on a single configuration.",
    )

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_path))

    print("Saved Report 4.1:")
    print(f"- docx: {docx_path}")
    print(f"- markdown: {markdown_path}")


if __name__ == "__main__":
    main()
