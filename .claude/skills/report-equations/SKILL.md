---
name: report-equations
description: Put native, editable Word equations (OMML) into the .docx reports built by this repo's build_report_*.py scripts, using src/omml.py. Use when writing or editing a report builder that has formulas (cost functions, rates, p-values, sqrt/frac/sub/superscripts), when the user asks for equations, OMML or "Office Math" in a Word report, or when a report shows formulas as plain text like sqrt(k log p / N) or beta*_j.
---

# Native Word equations in report DOCX files

Reports here are written once as Markdown and rendered to DOCX by a small python-docx renderer
(reference implementation: `build_report_5_0_0.py`). Equations are LaTeX inside the Markdown;
`src/omml.py` turns them into native OMML, so Word shows real, editable equations and GitHub
renders the same `.md` with MathJax.

pandoc is not used: `pypandoc` is installed in `.venv`, but no pandoc binary exists on this machine
(`pypandoc.get_pandoc_version()` raises OSError). See "If pandoc becomes available" at the end.

## 1. Write equations in the Markdown

- Inline: `$...$` inside a sentence, a bullet, a table cell, or a table header.
- Display: a line that contains only `$$...$$` (one line, blank line before and after).
- Multi-letter names must be upright: `\mathrm{AUC}_{\mathrm{gt}}`, `\text{size\_penalty}`.
  Bare letters are italic variables (`AUC` would render as A·U·C in italics).
- Reuse the metric constants pattern from `build_report_5_0_0.py`:
  `AUC_ALL = r"\mathrm{AUC}_{\mathrm{all}}"`, `AUC_GT`, `AUC_FS`, `BETA_J = r"\beta^*_j"`.

Supported LaTeX (anything else raises `ValueError` with the command name):
`\frac{a}{b}` · `\sqrt{a}` · `a^{b}` `a_{b}` `a_{b}^{c}` · `\sum_{i=1}^{n}` · `\left( ... \right)` (also `[ \{ |`)
· `\underbrace{a}_{\text{label}}` · `\text{}` `\mathrm{}` `\operatorname{}` · `\max \min \log \exp \std \det \Tr \sup \inf`
· Greek (`\alpha ... \omega`, `\varepsilon`, `\Theta`, `\Sigma`) · relations `\le \ge \ne \ll \gg \lesssim \gtrsim \approx \sim \in`
· `\cdot \times \pm \to \infty \circ` · escapes `\{ \} \# \% \_` · spaces `\, \; \quad \qquad`.
Not supported: `\begin{...}` environments (aligned, cases, matrices), `\hat`/`\bar` accents, `\binom`.
To add one, extend `SYMBOLS`/`FUNCTIONS` or the `_atom` dispatch in `src/omml.py` (OMML element
reference: m:acc for accents, m:eqArr for aligned rows, m:m for matrices), then re-run step 5.

## 2. Python-string gotchas in the builder

- Use raw strings for LaTeX: `r"$\sqrt{k}$"`. In a normal string `\t`, `\f`, `\r` become control characters.
- In f-strings, LaTeX braces must be doubled: `rf"\text{{gt\_penalty}} = {AUC_GT}"`.
  Prefer concatenating a raw string with an f-string over doubling many braces.
- Markdown tables: a literal `|` in a cell must be written `\|` (the 5.0.0 `_md_table` escapes it).
  Do not put `|` inside math in a table cell; write it as plain text outside the math, such as `|GT|`.

## 3. Renderer wiring (copy from build_report_5_0_0.py when starting a new builder)

- `from src.omml import add_math`
- `_add_runs(paragraph, text, size, bold)`: tokenizes `$math$`, `**bold**`, `` `code` ``;
  math tokens call `add_math(paragraph, latex)`.
- Block loop: a line starting with `$$` → `add_math(document.add_paragraph(), latex, display=True)`;
  the paragraph-joining loop must stop at lines starting with `$` (regex `[#|!`$-]`).
- Tables: split rows with `_split_table_row` (unescaped pipes only) and check that every row
  matches the header width; render header cells with `bold=True`, never by wrapping in `**`.
- Direct use without Markdown: `add_math(doc.add_paragraph("Rate: "), r"\theta^* = \sqrt{\frac{k \log d}{n}}")`.

## 4. Before rebuilding an existing report

The user opens the DOCX in Word and may edit or re-save it. A rebuild overwrites the file.
Check first: `unzip -p reports/<report>.docx docProps/app.xml` shows `<Application>Microsoft Office Word</Application>`
when Word saved it (python-docx files do not say Word), and compare the DOCX mtime with the `.md` mtime.
If Word saved it after the last build, ask before overwriting, or build to a new file name.

## 5. Verify

```bash
./.venv/bin/python <builder>.py
./.venv/bin/python .claude/skills/report-equations/scripts/validate_omml.py reports/<report>.docx
```

Expect `valid=True` and an equation count that matches the number of `$...$` / `$$...$$` spans.
The validator applies Markup Compatibility first, so Word-saved files (w14:paraId etc.) also pass.
Also confirm that no raw math is left in the DOCX text:
`python-docx` → no paragraph or table cell text contains `$`. And grep the `.md` for leftover
plain-text formulas (`sqrt(`, `beta*_j`, `>= 0.90`).
There is no LibreOffice here, so pages cannot be rendered; tell the user that the layout is
schema-valid but not visually checked, and ask them to open it in Word.

## If pandoc becomes available

Check with `./.venv/bin/python -c "import pypandoc; print(pypandoc.get_pandoc_version())"`.
If it works (for example after `pip install pypandoc_binary`, or `pypandoc.download_pandoc()` with the
user's approval), pandoc converts any LaTeX math to OMML and can be used per equation, keeping this
repo's renderer and styling:

```python
import pypandoc, zipfile, re, tempfile, os
def latex_to_omml_pandoc(latex: str) -> str:
    out = os.path.join(tempfile.mkdtemp(), "eq.docx")
    pypandoc.convert_text(f"$${latex}$$", "docx", format="markdown", outputfile=out)
    xml = zipfile.ZipFile(out).read("word/document.xml").decode()
    return re.search(r"<m:oMath>.*?</m:oMath>", xml, re.S).group(0)
```

Use it only as a fallback for constructs `src/omml.py` does not support. Converting the whole `.md`
with pandoc would drop the report styling (blue headings, centered captions, Table Grid) unless a
`--reference-doc` reproduces it.
