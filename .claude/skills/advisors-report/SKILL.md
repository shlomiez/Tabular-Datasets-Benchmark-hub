---
name: advisors-report
description: Write a short (1,200-2,000 words), B2-level English summary of a long phase report (reports/generating_hard_dataset_report_X_Y_Z.md / .docx) or of experiment outputs, for the user to read and present to their thesis advisors. Use when the user asks for an advisor report, an advisor summary, a short version of a phase report, or a summary to present to advisors.
---

# Advisor research summary

Use this skill when the user wants a research report (or a summary of a long report) that they will read themselves and present to their university thesis advisors. It is the second of the two reports of each version. The first is the full report (full-report skill). Write the summary from the full report after the full report is done. The user is a Hebrew speaker: all English must be at CEFR level B2 or lower.

## Scope: the current major version only

Use the same scope as the full report. Summary X.Y.Z covers all phases of major version X up to X.Y.Z. For example, 6.0.2 covers 6.0.0, 6.0.1 and 6.0.2.
- Earlier major versions (5.x.x, ...) get at most two or three sentences in "The goal": what they found and what question they left open. No tables or figures from them.
- Make the progress inside the major version visible: say what each phase added and how the key number changed (for example a small table with one row per phase).

## Inputs

Any of these:
- A long phase report. Prefer the Markdown twin `reports/generating_hard_dataset_report_X_Y_Z.md` that the `build_report_X_Y_Z.py` script writes next to the .docx. Only if there is no .md, convert the .docx (`pandoc report.docx -t markdown -o report.md`).
- Experiment outputs: result tables (CSV/JSON), logs, plots, and the code (for example `src/sample_gating.py`).
- Notes from the user about what is new in this phase.

Read everything before writing. Find: the research question of this phase, what is new, the main numbers, the final verdict, the limitations and the roadmap. Results sections and "Verdict" / "What we learned" sections usually hold the core.

## Target

- Length: about 1,200 to 2,000 words (roughly 10% of a long report). The reader must get the main message from the first section alone.
- Every number must come from the source. Never invent or round in a way that changes meaning. Keep seed counts, splits and p-values exact.
- Report on the honest split: say clearly which numbers are on unseen (holdout) data.

## Language rules (B2 English)

- Short sentences (under about 20 words). One idea per sentence.
- Common words. Explain each technical term in simple words the first time (for example: "adversarial = harder than random subsets of the same size").
- Active voice: "We tested", "STG keeps".
- No idioms, no rare phrasal verbs, no long noun chains.
- Keep standard field names exactly (AUC_all, AUC_AFTER_FS, AUC_gt, Cost_1, ANOVA, LinearSVC, ExtraTrees), because the advisors know them.
- Use bold for the key answer in a bullet or paragraph.

## Structure

1. **Title + date.** Example: "Generating Hard Datasets - Phase N Summary".
2. **Summary.** First sentence = the main result. Then the phase question in one line, then 3 to 5 bullets with short answers (yes / almost / no + the key number), then one small table (at most 4 rows) with the overall picture.
3. **The goal.** What success means (for example the three Hard conditions as a small table: condition, meaning in simple words, limit), the data splits, and the control test.
4. **What we built.** One subsection per new method or change. For each: the idea in plain words, why it is needed, and one small table if there is a cost or speed comparison. For a new algorithm, add a "How it works, step by step" part with numbered phases (start, model/surrogate, loss, training, checking, final choice), the 2 to 4 key formulas as display math (see Output), and its training figure.
5. **Main results.** Split by experiment block (for example A. synthetic, B. phase diagram, C. real data, D. new in this phase). Bullets with the key numbers. At most one small table per block. Put the most important original figure after each block, with a one-line caption in simple English. Reuse the plots the full report already links (`../output/phase_X_Y_Z/report_plots/*.png`); do not copy or extract images.
6. **What we learned.** 3 to 6 numbered lessons, each with bold first words. Then **Limitations** as short bullets.
7. **Next steps.** A numbered list, top priority first, each with bold first words and one sentence.

Do not add a methodology appendix, full per-method tables or reproduction details. If the advisors need them, point to the full report in one line.

## Summary charts

The full report's figures are often dense, with many panels. The summary may add **one or two new, simple charts** that show the main message at a glance. A good example: holdout AUC per method next to its size-matched control, with a line at the Hard threshold, and one bar group per phase of this major version.
- Make them with a small script `build_summary_X_Y_Z.py` that reads the same CSV outputs the full report uses. Save them to `output/phase_X_Y_Z/summary_plots/`. Never type numbers into a chart by hand.
- One message per chart. At most 2 panels. Large fonts (`TITLE_SIZE`, `LABEL_SIZE`, `TICK_SIZE`, `LEGEND_SIZE` from `src.hardening`). Follow `.github/instructions/plotting-style.instructions.md` for colors and markers.
- The title of the chart says the result in words (for example "STG-DualProxy is Hard on test, not on holdout").
- Otherwise prefer the full report's original figures. Use at most about 5 figures in total.

## What to cut from a long report

- Full tables with every method, cost and split: keep only the rows that support a claim.
- Hyper-parameter details, except for the ones that explain a result.
- Repeated results (the same finding in the summary, results and discussion: say it once).
- Calibration and reproduction appendices: one sentence at most.

## Output

- Write `reports/generating_hard_dataset_summary_X_Y_Z.md` (same version as the source report) and its Word twin `reports/generating_hard_dataset_summary_X_Y_Z.docx`. Never use a fixed name that the next phase would overwrite.
- Link figures relative to `reports/`, the same way the full report does: `![Caption.](../output/phase_X_Y_Z/report_plots/<plot>.png)`.
- Build the .docx with the repo renderer, not pandoc, so the two files cannot drift and formulas become native Word equations (OMML):
  ```bash
  ./.venv/bin/python -c "from pathlib import Path; from build_report_5_0_0 import _render_docx; md=Path('reports/generating_hard_dataset_summary_X_Y_Z.md'); _render_docx(md.read_text(), md.parent, md.with_suffix('.docx'))"
  ```
- Write Markdown the renderer understands:
  - Inline math as `$...$`; display math as one line `$$...$$` (no multi-line `$$` blocks). Use the LaTeX names of the full report (for example `\mathrm{AUC}_{\mathrm{gt}}`, `\mathrm{Cost}_1`). See the report-equations skill for what `src/omml.py` supports.
  - Only `**bold**` and `` `code` `` inline; no italics, no links.
  - Lists: use `- ` bullets. Numbered lines (`1. ...`) are not a list in the renderer and consecutive ones merge into one paragraph, so put a blank line between numbered items.
  - Tables: every row must have the same number of cells as the header, or the renderer raises.
  - Each figure on its own line, starting with `![`.
- If you add summary charts, `build_summary_X_Y_Z.py` makes the charts and then renders the .docx in the same run.
- After writing, check the result: every number against the full report, no sentence over about 25 words, nothing from earlier major versions beyond the short reminder, all figure paths exist, and the .docx builds without errors.
- In the final message, say in one or two lines what was kept and what was cut.
