#!/usr/bin/env python3
"""Build Report 4.0: corrected spiked-covariance + Madelon hardening tracks only.

Report 4.0 regenerates exactly two of Report 3's tracks with the seed-averaged FS-selector
winner rule (evaluate_method_rows_per_selector: every FS candidate -- ANOVA/ExtraTrees/
LinearSVC -- is scored on every seed, and the reported winner is whichever selector has the
best AUC_AFTER_FS averaged across seeds, not a noisier per-seed best-of-three):

1. Model 1 (Non-Redundant Spiked Covariance): the corrected local-SNR sweep from
   run_report_3_2_3_snr_local_fix.py, now with an SNR=1000 sanity point appended above the
   original SNR=5 top of the sweep (verifies the fixed sigma calibration recovers the ground
   truth support essentially perfectly when the signal totally dominates the noise).
2. Model 2 (Non-Linear Redundancy-Free Madelon): the winning Optuna configuration from
   Report 3 (N=375, P=3500, class_sep=1.998) is reused as-is (no re-search) and only the
   hardening/FS run -- now via run_hardening_benchmark.py --track madelon, which regenerates
   the Madelon dataset fresh per seed and shares the same evaluate_method_rows_per_selector +
   seed-averaged-winner protocol as track 1 -- is rerun.

The old (uncorrected, global-SNR) sweep and the XOR / linear-SNR tracks from Report 3 are
intentionally NOT regenerated here.

Reuses the docx-building helpers from build_snr_madelon_report.py.
"""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description="Build Report 4.0 (spiked-covariance + Madelon only).")
    parser.add_argument("--snr-output-root", default="output/snr_local_fix_4_0")
    parser.add_argument("--madelon-output-root", default="output/madelon_hardening_4_0")
    parser.add_argument("--docx-output", default="reports/feature-selection-report-4.0-hardening.docx")
    parser.add_argument("--markdown-output", default="reports/feature-selection-report-4.0-hardening.md")
    return parser.parse_args()


def _fmt_mu_sigma(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


# ---------------------------------------------------------------------------
# Section 2: spiked covariance
# ---------------------------------------------------------------------------


def _snr_sweep_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in summary.sort_values("snr", ascending=False).iterrows():
        rows.append(
            {
                "SNR": f"{row['snr']:g}",
                "AUC_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "FS_Selector": row["fs_selector"],
                "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                "AUC_gt": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
            }
        )
    return pd.DataFrame(rows)


def _snr_facts(summary: pd.DataFrame) -> dict[str, str]:
    ordered = summary.sort_values("snr", ascending=False).reset_index(drop=True)
    sanity = ordered.iloc[0]
    hi = ordered.iloc[1]
    lo = ordered.iloc[-1]
    return {
        "snr_sanity": f"{sanity['snr']:g}",
        "recall_sanity": _fmt_mu_sigma(sanity["recall_fs_mean"], sanity["recall_fs_std"]),
        "auc_after_fs_sanity": _fmt_mu_sigma(sanity["auc_after_fs_mean"], sanity["auc_after_fs_std"]),
        "auc_gt_sanity": _fmt_mu_sigma(sanity["auc_gt_all_mean"], sanity["auc_gt_all_std"]),
        "snr_hi": f"{hi['snr']:g}",
        "snr_lo": f"{lo['snr']:g}",
        "auc_gt_hi": _fmt_mu_sigma(hi["auc_gt_all_mean"], hi["auc_gt_all_std"]),
        "auc_gt_lo": _fmt_mu_sigma(lo["auc_gt_all_mean"], lo["auc_gt_all_std"]),
        "recall_hi": _fmt_mu_sigma(hi["recall_fs_mean"], hi["recall_fs_std"]),
        "recall_lo": _fmt_mu_sigma(lo["recall_fs_mean"], lo["recall_fs_std"]),
        "auc_all_min": f"{ordered['auc_all_mean'].min():.3f}",
        "auc_all_max": f"{ordered['auc_all_mean'].max():.3f}",
    }


# ---------------------------------------------------------------------------
# Section 3: Madelon
# ---------------------------------------------------------------------------


def _method_order(present: list[str]) -> list[str]:
    ordered = [m for m in METHOD_STYLES if m in present]
    ordered += [m for m in present if m not in ordered]
    return ordered


def _madelon_core_table(summary: pd.DataFrame) -> pd.DataFrame:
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
            }
        )
    return pd.DataFrame(rows)


def _madelon_fs_table(summary: pd.DataFrame) -> pd.DataFrame:
    part = summary.set_index("method")
    methods = _method_order(part.index.tolist())
    rows = []
    for method in methods:
        row = part.loc[method]
        rows.append(
            {
                "Method": method,
                "FS_Selector": row["fs_selector"],
                "AUC_AFTER_FS": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                "Precision_FS": _fmt_mu_sigma(row["precision_fs_mean"], row["precision_fs_std"]),
                "Recall_FS": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                "F1_FS": _fmt_mu_sigma(row["f1_fs_mean"], row["f1_fs_std"]),
            }
        )
    return pd.DataFrame(rows)


def _madelon_facts(summary: pd.DataFrame) -> dict[str, str]:
    part = summary.set_index("method")
    baseline = part.loc["Baseline"]
    hardened = {m: part.loc[m] for m in ("Random Peeling", "Simulated Annealing", "Genetic Algorithm") if m in part.index}
    best_drop_method = min(hardened, key=lambda m: hardened[m]["auc_all_mean"]) if hardened else None
    facts = {
        "baseline_auc_all": _fmt_mu_sigma(baseline["auc_all_mean"], baseline["auc_all_std"]),
        "baseline_n": f"{baseline['dataset_size_n_mean']:.0f}",
        "baseline_auc_gt": _fmt_mu_sigma(baseline["auc_gt_all_mean"], baseline["auc_gt_all_std"]),
    }
    if best_drop_method is not None:
        row = hardened[best_drop_method]
        facts.update(
            {
                "hardest_method": best_drop_method,
                "hardest_auc_all": _fmt_mu_sigma(row["auc_all_mean"], row["auc_all_std"]),
                "hardest_n": f"{row['dataset_size_n_mean']:.0f}",
                "hardest_auc_gt": _fmt_mu_sigma(row["auc_gt_all_mean"], row["auc_gt_all_std"]),
                "hardest_auc_after_fs": _fmt_mu_sigma(row["auc_after_fs_mean"], row["auc_after_fs_std"]),
                "hardest_recall_fs": _fmt_mu_sigma(row["recall_fs_mean"], row["recall_fs_std"]),
                "hardest_selector": row["fs_selector"],
            }
        )
    return facts


# ---------------------------------------------------------------------------
# Section 4: mechanism analysis + hardening-design suggestions
# ---------------------------------------------------------------------------


_ANALYSIS_MECHANISM = (
    "The sample-selection hardening loop (Simulated Annealing / Genetic Algorithm, "
    "build_subset_evaluator in src/hardening.py) only ever chooses a *row mask* over the "
    "training pool -- it never touches which columns exist or how separable the 5 active "
    "columns are. Its cost function is size(w) + hardness_penalty(w) + gt_penalty(w) + "
    "size_penalty(w) + balance_penalty(w), where hardness_penalty fires when auc_all (an "
    "ExtraTrees fit on *all* P=3500 features) exceeds 0.70, and gt_penalty fires when "
    "auc_gt_all (an oracle ExtraTrees fit on the 5 known-active columns only) drops below "
    "0.90. In other words, the optimizer is explicitly rewarded for keeping the oracle's "
    "view of the ground truth almost perfectly intact -- it is only asked to defeat a "
    "classifier that has to search for the 5 useful columns among 3500."
)

_ANALYSIS_WHY_ROWS_DONT_HURT_GT = (
    "Row removal can only hurt a classifier by shrinking its training sample; it cannot "
    "corrupt the class-conditional distribution of the surviving rows. A 5-dimensional, "
    "well-separated classification problem (class_sep=1.998) is sample-efficient: fitting "
    "and evaluating it well needs far fewer than 50 rows, which is exactly the floor "
    "(min_dataset_size / tau) every hardening method in this benchmark is constrained to "
    "stay above. That is why auc_gt_all barely moves -- from baseline's "
    "{baseline_auc_gt} down to only {hardest_auc_gt} even for {hardest_method}, the method "
    "that pushed auc_all lowest ({hardest_auc_all}, vs. baseline {baseline_auc_all}). "
    "auc_all collapses instead because fewer training rows make the *search* problem -- "
    "telling which 5 of 3500 columns matter, inside a depth-3-capped ExtraTrees "
    "(fit_etree_auc deliberately underpowers classifiers on wide feature matrices so they "
    "cannot just memorize noise correlations) -- much harder, without ever degrading the "
    "signal on the 5 columns themselves. Any procedure that manages to isolate those 5 "
    "columns -- an oracle, or a real FS selector such as {hardest_selector} -- recovers "
    "nearly all of that intact signal: AUC_AFTER_FS={hardest_auc_after_fs} at "
    "Recall_FS={hardest_recall_fs}, i.e. even a selector that misses some of the true "
    "columns still lands close to the oracle ceiling."
)

_ANALYSIS_SUGGESTIONS = [
    (
        "Stop constraining AUC_gt as a floor; make it (or a real FS-recovered AUC, not the "
        "oracle GT-column AUC) part of what is minimized. gt_penalty currently *protects* "
        "the ground-truth signal by penalizing the optimizer for letting auc_gt_all fall "
        "below 0.90 -- exactly the opposite of what \"harden against FS success\" requires. "
        "Replace it with a term that penalizes auc_after_fs (evaluated the way "
        "evaluate_all_fs_candidates already does, over ANOVA/ExtraTrees/LinearSVC) staying "
        "high, so the optimizer is rewarded for candidates where the FS-selected subset "
        "*also* fails, not just the full-feature fit."
    ),
    (
        "Add a signal-level hardening lever, not just a row mask. The spiked-covariance "
        "track already demonstrates the lever that actually works: reducing the local SNR "
        "on the active columns (generate_spiked_covariance.py's sigma calibrated on the "
        "active support) drives AUC_gt and Recall_FS to chance. The Madelon/sample-subset "
        "optimizer has no equivalent -- it cannot touch class_sep or inject per-column "
        "noise on the 5 active features. Extending the SA/GA decision variable to include a "
        "noise-injection or class_sep-shrinkage knob on the active columns (evaluated "
        "alongside, or instead of, the row mask) would let hardening directly attack the "
        "quantity that FS recovery actually depends on."
    ),
    (
        "Treat the auc_all/auc_after_fs gap itself as the thing being minimized. A dataset "
        "is only genuinely hardened against FS if both quantities are low *and close "
        "together*; the current objective only constrains auc_all and protects auc_gt, so "
        "a large gap (as seen here: {hardest_auc_all} vs. {hardest_auc_after_fs}) is not "
        "just permitted but effectively guaranteed by construction. Scoring candidates on "
        "something like max(auc_all, auc_after_fs) instead of auc_all alone would close "
        "that loophole directly."
    ),
    (
        "Recognize the limits of a pure sample-selection lever for low-|GT| tracks: with "
        "only 5 informative dimensions, no feasible row-count floor is likely to prevent "
        "near-ceiling recovery once the right columns are found, since 5-D fits need very "
        "few rows. Row-subsetting hardening is better suited to tracks where |GT| (or the "
        "effective dimensionality of the signal) is large relative to the sample floor; for "
        "small-|GT| tracks like this Madelon configuration, signal-corruption levers "
        "(SNR/class_sep/label noise) should be the primary hardening mechanism, with "
        "row-subsetting as a secondary, not primary, knob."
    ),
]


def _build_markdown(
    snr_dir: Path,
    snr_table: pd.DataFrame,
    snr_facts: dict[str, str],
    snr_plot: Path,
    madelon_dir: Path,
    madelon_core: pd.DataFrame,
    madelon_fs: pd.DataFrame,
    madelon_facts: dict[str, str],
    madelon_plot: Path,
) -> str:
    return f"""# Report 4.0: Dataset Hardening Benchmark (Spiked Covariance + Madelon, Corrected FS-Winner Rule)

Regenerates only two of Report 3's tracks -- Model 1 (Non-Redundant Spiked Covariance) and
Model 2 (Non-Linear Redundancy-Free Madelon) -- under a corrected feature-selector winner
rule: every FS candidate (ANOVA, ExtraTrees, LinearSVC) is scored on every seed
(`evaluate_method_rows_per_selector` in `src/hardening.py`), and the reported winner is
whichever selector has the best `AUC_AFTER_FS` *averaged across seeds*, instead of the
noisier per-seed best-of-three both tracks used independently in Report 3. The old
(uncorrected, global-SNR) spiked-covariance sweep and the XOR / linear-SNR tracks are
intentionally not regenerated here.

## 1. Model 1: Non-Redundant Spiked Covariance (corrected local-SNR sigma, seed-averaged winner)

Source: `{snr_dir}`

Spiked-covariance data, N=200 (100 train / 100 test), P=5000, 5 active features. SNR sweep
extended above the original top (SNR=5) with an SNR=1000 sanity point to verify the fixed
sigma calibration (calibrated on the 5 active/ground-truth columns only, not the full
P=5000 matrix) recovers the ground truth essentially perfectly once the signal totally
dominates the noise: at SNR={snr_facts['snr_sanity']}, Recall_FS={snr_facts['recall_sanity']}
and AUC_AFTER_FS={snr_facts['auc_after_fs_sanity']} (matching AUC_gt={snr_facts['auc_gt_sanity']}).

{_markdown_table(snr_table)}

Figure (docx version only): `{snr_plot}`.

With the fix, AUC_gt falls monotonically from {snr_facts['auc_gt_hi']} at SNR={snr_facts['snr_hi']}
to {snr_facts['auc_gt_lo']} at SNR={snr_facts['snr_lo']} -- indistinguishable from random
guessing at the lowest SNR. Recall_FS falls from {snr_facts['recall_hi']} to
{snr_facts['recall_lo']} over the same range. AUC_all stays flat and near chance
(~{snr_facts['auc_all_min']}-{snr_facts['auc_all_max']}) across the whole sweep, since it is
always dominated by the 4995 pure-noise columns regardless of the active-column SNR.

## 2. Model 2: Non-Linear Redundancy-Free Madelon (winning Optuna config reused, seed-averaged winner)

Source: `{madelon_dir}`

Winning configuration reused from Report 3 without re-running Optuna: N=375 (188 pool / 187
test), P=3500 features, n_informative=|GT|=5, class_sep=1.998 (sklearn make_classification,
n_redundant=0, n_repeated=0, hypercube=True, n_clusters_per_class=2 -- the 5 active features
must jointly encode class membership through which hypercube-vertex cluster a sample falls
near, a non-linear multi-feature-synergy structure). Only the hardening/FS run is regenerated,
now on the seed-averaged-winner protocol.

### Sample-selection outcome and GT recovery (mean +/- std)

{_markdown_table(madelon_core)}

### FS test: k=|GT|=5 exact-budget FS, seed-averaged winning selector (mean +/- std)

{_markdown_table(madelon_fs)}

Figure (docx version only): `{madelon_plot}`.

Baseline (no sample-selection hardening) AUC_all is {madelon_facts.get('baseline_auc_all', 'n/a')}
on N={madelon_facts.get('baseline_n', 'n/a')} pool samples. The hardest sample-selection
method by AUC_all is {madelon_facts.get('hardest_method', 'n/a')}
(AUC_all={madelon_facts.get('hardest_auc_all', 'n/a')} on
N={madelon_facts.get('hardest_n', 'n/a')} samples), yet its
AUC_AFTER_FS={madelon_facts.get('hardest_auc_after_fs', 'n/a')} using the
{madelon_facts.get('hardest_selector', 'n/a')} selector at
Recall_FS={madelon_facts.get('hardest_recall_fs', 'n/a')} -- i.e. selecting down to just the
k=5 FS-chosen columns and refitting recovers most of the baseline's separability even though
the full-feature AUC_all collapsed.

## 3. Why does AUC_AFTER_FS recover after sample-selection hardening drops AUC_all, and how to prevent it

### 3.1 Mechanism

{_ANALYSIS_MECHANISM}

{_ANALYSIS_WHY_ROWS_DONT_HURT_GT.format(**madelon_facts)}

### 3.2 Suggestions for hardening that also defeats AUC_AFTER_FS

{chr(10).join(f"{i}. {s.format(**madelon_facts)}" for i, s in enumerate(_ANALYSIS_SUGGESTIONS, start=1))}
"""


def main() -> None:
    args = _parse_args()

    snr_dir = _resolve_run_dir(Path(args.snr_output_root), "snr_local_fix_summary_mu_sigma.csv")
    snr_summary = pd.read_csv(snr_dir / "snr_local_fix_summary_mu_sigma.csv")
    snr_table = _snr_sweep_table(snr_summary)
    snr_facts = _snr_facts(snr_summary)
    snr_plot = snr_dir / "plots" / "snr_local_fix_sweep.png"

    madelon_dir = _resolve_run_dir(Path(args.madelon_output_root), "hardening_summary_mu_sigma.csv")
    madelon_summary = pd.read_csv(madelon_dir / "hardening_summary_mu_sigma.csv")
    madelon_summary = madelon_summary.loc[madelon_summary["track"] == "madelon"]
    madelon_core = _madelon_core_table(madelon_summary)
    madelon_fs = _madelon_fs_table(madelon_summary)
    madelon_facts = _madelon_facts(madelon_summary)
    madelon_plot = madelon_dir / "plots" / "madelon_fs_scenario_comparison.png"

    docx_path = Path(args.docx_output).expanduser().resolve()
    markdown_path = Path(args.markdown_output).expanduser().resolve()
    ensure_dir(docx_path.parent)
    ensure_dir(markdown_path.parent)

    markdown_path.write_text(
        _build_markdown(
            snr_dir, snr_table, snr_facts, snr_plot,
            madelon_dir, madelon_core, madelon_fs, madelon_facts, madelon_plot,
        ),
        encoding="utf-8",
    )

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    document = Document()
    _style_document(document)
    title = document.add_heading("Report 4.0: Dataset Hardening Benchmark", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph(
        "Corrected FS-selector winner rule (seed-averaged AUC_AFTER_FS), spiked covariance "
        "+ Madelon tracks only"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_heading(document, "1. What changed from Report 3", 1)
    _add_paragraph(
        document,
        "FS-selector winner rule (both tracks): every FS candidate (ANOVA, ExtraTrees, "
        "LinearSVC) is scored on every seed (evaluate_method_rows_per_selector in "
        "src/hardening.py), and the reported winner is whichever selector has the best "
        "AUC_AFTER_FS averaged across seeds -- not a per-seed best-of-three, which lets "
        "different seeds crown different 'winning' algorithms and biases the reported "
        "AUC_AFTER_FS upward. The Madelon track now runs through run_hardening_benchmark.py "
        "--track madelon (which regenerates the dataset fresh per seed) and shares the same "
        "src/hardening.py protocol already used by the spiked-covariance fix "
        "(run_report_3_2_3_snr_local_fix.py), so both tracks now report FS results the "
        "same way.",
    )
    _add_paragraph(
        document,
        "SNR=1000 sanity point added: the spiked-covariance sweep now includes an SNR=1000 "
        "point above the original SNR=5 top, verifying that the corrected local-SNR sigma "
        "calibration recovers the ground truth essentially perfectly (Recall_FS -> 1.0, "
        "AUC_AFTER_FS -> AUC_gt) once the signal totally dominates the noise.",
    )
    _add_paragraph(
        document,
        "Madelon: the winning Optuna configuration from Report 3 (N=375, P=3500, "
        "class_sep=1.998) is reused as-is -- Optuna is not re-run -- only the hardening/FS "
        "evaluation is regenerated.",
    )
    _add_paragraph(
        document,
        "Scope: only the corrected spiked-covariance and Madelon tracks are regenerated "
        "here. The old (uncorrected, global-SNR) spiked-covariance sweep and the XOR / "
        "linear-SNR tracks from Report 3 are intentionally not rerun.",
    )

    _add_heading(document, "2. Model 1: Non-Redundant Spiked Covariance", 1)
    _add_paragraph(document, f"Source run directory: {snr_dir}")
    _add_paragraph(
        document,
        "Spiked-covariance data, N=200 (100 train / 100 test), P=5000, 5 active features. "
        f"SNR sweep extended above the original top (SNR=5) with an SNR="
        f"{snr_facts['snr_sanity']} sanity point: Recall_FS={snr_facts['recall_sanity']}, "
        f"AUC_AFTER_FS={snr_facts['auc_after_fs_sanity']} (matching "
        f"AUC_gt={snr_facts['auc_gt_sanity']}), confirming the fixed sigma calibration "
        "(calibrated on the 5 active/ground-truth columns only) recovers the ground truth "
        "essentially perfectly once the signal totally dominates the noise.",
    )
    _add_table(document, snr_table, "Table 1. Corrected SNR sweep + SNR=1000 sanity point (mean ± std over 3 seeds)")
    if snr_plot.exists():
        _add_picture(
            document,
            snr_plot,
            "Figure 1. AUC_all, AUC_gt, AUC_AFTER_FS, and Recall_FS vs. SNR "
            "(log x-axis, mean ± std over 3 seeds; dotted line = chance level 0.5).",
        )
    _add_paragraph(
        document,
        f"With the fix, AUC_gt falls monotonically from {snr_facts['auc_gt_hi']} at "
        f"SNR={snr_facts['snr_hi']} to {snr_facts['auc_gt_lo']} at SNR={snr_facts['snr_lo']} "
        "-- indistinguishable from random guessing at the lowest SNR. Recall_FS falls from "
        f"{snr_facts['recall_hi']} to {snr_facts['recall_lo']} over the same range. AUC_all "
        f"stays flat and near chance (~{snr_facts['auc_all_min']}-{snr_facts['auc_all_max']}) "
        "across the whole sweep, since it is always dominated by the 4995 pure-noise "
        "columns regardless of the active-column SNR.",
    )

    _add_heading(document, "3. Model 2: Non-Linear Redundancy-Free Madelon", 1)
    _add_paragraph(document, f"Source run directory: {madelon_dir}")
    _add_paragraph(
        document,
        "Winning configuration reused from Report 3 without re-running Optuna: N=375 (188 "
        "pool / 187 test), P=3500 features, n_informative=|GT|=5, class_sep=1.998 (sklearn "
        "make_classification, n_redundant=0, n_repeated=0, hypercube=True, "
        "n_clusters_per_class=2 -- the 5 active features must jointly encode class "
        "membership through which hypercube-vertex cluster a sample falls near, a "
        "non-linear multi-feature-synergy structure). Only the hardening/FS run is "
        "regenerated, now on the seed-averaged-winner protocol.",
    )
    _add_table(document, madelon_core, "Sample-selection outcome and GT recovery (mean ± std)")
    _add_table(document, madelon_fs, "FS test: k=|GT|=5 exact-budget FS, seed-averaged winning selector (mean ± std)")
    if madelon_plot.exists():
        _add_picture(document, madelon_plot, "Figure 2. Model 2 (non-linear Madelon) -- hardening method comparison.")
    _add_paragraph(
        document,
        f"Baseline (no sample-selection hardening) AUC_all is "
        f"{madelon_facts.get('baseline_auc_all', 'n/a')} on N="
        f"{madelon_facts.get('baseline_n', 'n/a')} pool samples. The hardest sample-selection "
        f"method by AUC_all is {madelon_facts.get('hardest_method', 'n/a')} (AUC_all="
        f"{madelon_facts.get('hardest_auc_all', 'n/a')} on N="
        f"{madelon_facts.get('hardest_n', 'n/a')} samples), yet its AUC_AFTER_FS="
        f"{madelon_facts.get('hardest_auc_after_fs', 'n/a')} using the "
        f"{madelon_facts.get('hardest_selector', 'n/a')} selector at Recall_FS="
        f"{madelon_facts.get('hardest_recall_fs', 'n/a')} -- selecting down to just the k=5 "
        "FS-chosen columns and refitting recovers most of the baseline's separability even "
        "though the full-feature AUC_all collapsed.",
    )

    _add_heading(
        document,
        "4. Why does AUC_AFTER_FS recover after sample-selection hardening drops AUC_all, "
        "and how to prevent it",
        1,
    )
    _add_heading(document, "4.1 Mechanism", 2)
    _add_paragraph(document, _ANALYSIS_MECHANISM)
    _add_paragraph(document, _ANALYSIS_WHY_ROWS_DONT_HURT_GT.format(**madelon_facts))
    _add_heading(document, "4.2 Suggestions for hardening that also defeats AUC_AFTER_FS", 2)
    for suggestion in _ANALYSIS_SUGGESTIONS:
        _add_paragraph(document, suggestion.format(**madelon_facts))

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_path))

    print("Saved Report 4.0:")
    print(f"- docx: {docx_path}")
    print(f"- markdown: {markdown_path}")


if __name__ == "__main__":
    main()
