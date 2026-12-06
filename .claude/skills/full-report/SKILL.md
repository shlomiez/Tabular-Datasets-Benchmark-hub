---
name: full-report
description: Write or extend the full technical phase report for this repo (reports/generating_hard_dataset_report_X_Y_Z.md / .docx) and its build_report_X_Y_Z.py builder. Use when the user asks for a new phase report, a full report, to update or extend a phase report, or to document a finished experiment phase. The short advisor version is a separate step (advisors-report skill).
---

# Full phase report

Each version has two reports:
1. **Full report** (this skill): the complete record of the phase. A reader must be able to understand and reproduce every result from it.
2. **Advisor summary** (advisors-report skill): short, simple English, built from the full report after it is done.

Write the full report first. The summary takes all its numbers from it.

## Scope: the current major version only

Report X.Y.Z covers all phases of major version X up to and including X.Y.Z. For example, 6.0.2 covers 6.0.0, 6.0.1 and 6.0.2.
- Earlier major versions (5.x.x, 4.x.x, ...) appear only in **Background**: at most half a page with the key result and the open question each one left, plus the file name of its report. Do not repeat their tables, figures or methods. You may cite a past number in one sentence when it explains a decision.
- Inside the major version, mark what each phase added (for example "(new in 6.0.2)"), so the reader can see the progress.
- A new major version (X.0.0) starts a fresh document. Do not copy the previous major version's sections.

## Length

About 6,000 to 10,000 words of main text, not counting appendices. Cut by removing repetition, not information:
- Say each finding once, in the section where it is measured. The summary and the verdict point back to it.
- Full per-seed and per-method tables go in appendices, or stay as CSVs that the report links to by path.

## What must be in it

- The research question of the phase, and why it follows from the previous phase.
- The method in full: idea, formulas, algorithm steps, and **implementation details**: files and functions (for example `src/sample_gating.py::...`), hyperparameters with their values, budgets, seeds, splits, and any change to shared code.
- The protocol: datasets, splits (search / test / holdout), controls, statistical tests, and the Hard conditions.
- All results that support or reject a claim, with exact numbers, seed counts and p-values. Say which split each number is on. The holdout split is the honest one.
- Failed or negative results, and bugs that were found and fixed (what was wrong, what changed, which results are affected).
- Verdict, limitations, roadmap.
- Reproduction: the exact commands, output directories and builder script.

## Structure

Follow the Phase 6 layout:

1. **Title**: `# Report X.Y.Z: <topic>`, then one paragraph saying what this report covers and what is new.
2. **Executive Summary**: what is new (one bullet per phase of this major version), key results, the answer to the phase question.
3. **Background**: the short recap of earlier major versions (see Scope).
4. **Mathematical Framework and Algorithms**: cost functions, each method with formulas and step-by-step algorithm, implementation details, benchmark protocol.
5. **Results**: one section per experiment block (Part A synthetic, Part B Madelon grid, Part C real data, then one section per new experiment of this phase). Each section has its table, figure, controls, tests and a short "reading the results" paragraph.
6. **Theoretical Synthesis, Discussion and Roadmap**: what we learned, limitations, roadmap.
7. **Appendices**: calibration, reproduction, full tables, per-seed results.

## How to build it

- Write a builder script `build_report_X_Y_Z.py` at the repo root. It reads the run outputs (CSV/JSON under `output/phase_X_Y_Z/`), computes every table and test, makes the plots, prints the summary tables to stdout, and writes both the Markdown and the DOCX. Do not type result numbers by hand into the text. Put them in with f-strings from the computed tables.
- Reuse helpers from earlier builders instead of copying them: `from build_report_5_0_0 import _fmt, _fmt_p, _md_table, _render_docx`. Reuse loaders and plots from the previous builder of the same major version.
- Render the DOCX from the same Markdown with `_render_docx(markdown, md_path.parent, docx_path)`, so the two files cannot drift apart.
- Formulas: inline `$...$` and one-line `$$...$$`, rendered as native Word equations (OMML). Follow the report-equations skill.
- Renderer limits: `- ` bullets only (consecutive `1.` lines merge into one paragraph), only `**bold**` and `` `code` `` inline, table rows must match the header width, each figure on its own line starting with `![`.
- Plots go to `output/phase_X_Y_Z/report_plots/` and are linked from `reports/` as `../output/phase_X_Y_Z/report_plots/<plot>.png`. Follow `.github/instructions/plotting-style.instructions.md` and use the font sizes from `src.hardening` (`TITLE_SIZE`, `LABEL_SIZE`, `TICK_SIZE`, `LEGEND_SIZE`).
- Output: `reports/generating_hard_dataset_report_X_Y_Z.md` and `.docx`. Never overwrite the report of another version.
- Do not edit run outputs under `output/` or older reports.

## Checks before you finish

- The builder runs from start to end: `./.venv/bin/python build_report_X_Y_Z.py`.
- No section repeats tables or figures from an earlier major version.
- Every claim in the summary and verdict points to a measured result in the body.
- All figure paths exist and the DOCX opens with its equations.
- Then offer to write the advisor summary with the advisors-report skill.
