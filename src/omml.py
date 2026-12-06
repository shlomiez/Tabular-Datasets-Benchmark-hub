"""Convert a small LaTeX subset to Office Math Markup Language (OMML) for python-docx reports.

Supported: \\frac{a}{b}, \\sqrt{a}, a^{b}, a_{b}, a_{b}^{c}, \\sum_{a}^{b}, \\left( ... \\right),
\\underbrace{a}_{b},
\\text{...} / \\mathrm{...} (upright text), \\max/\\min/\\log/... (upright function names),
Greek letters, common relations/operators, and escaped characters (\\{ \\} \\# \\% \\_ \\,).
This is enough for the hardening-report equations; it is not a general LaTeX parser.

Usage:
    from src.omml import add_math
    add_math(paragraph, r"\\theta^* = \\sqrt{\\frac{k \\log d}{n}}", display=False)
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from docx.oxml import parse_xml

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε", "theta": "θ",
    "circ": "∘",
    "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω", "Theta": "Θ", "Sigma": "Σ", "Omega": "Ω", "Phi": "Φ", "Delta": "Δ", "nabla": "∇", "partial": "∂",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "ll": "≪", "gg": "≫",
    "lesssim": "≲", "gtrsim": "≳", "approx": "≈", "sim": "∼", "in": "∈", "notin": "∉",
    "cdot": "·", "times": "×", "pm": "±", "to": "→", "rightarrow": "→", "infty": "∞",
    "mid": "|", "ldots": "…", "dots": "…", "cap": "∩", "cup": "∪", "subset": "⊂",
    "{": "{", "}": "}", "#": "#", "%": "%", "_": "_", "&": "&", "|": "‖",
    ",": " ", ";": " ", " ": " ", "quad": " ", "qquad": "  ",
}
UPRIGHT_SYMBOLS = {",", ";", " ", "quad", "qquad", "{", "}", "#", "%", "_", "&"}
FUNCTIONS = {"max", "min", "log", "exp", "std", "Var", "sup", "inf", "arg", "det", "Tr", "sign"}
SCRIPT_CHARS = {"^", "_"}
TEXT_CHARS = {"-": "−", "*": "*", "'": "′"}


def _run(text: str, upright: bool = False) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ""
    return (
        f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
        f'<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'
    )


class _Parser:
    def __init__(self, src: str):
        self.s = src
        self.i = 0

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def _command(self) -> str:
        self.i += 1  # skip backslash
        start = self.i
        if self.i < len(self.s) and self.s[self.i].isalpha():
            while self.i < len(self.s) and self.s[self.i].isalpha():
                self.i += 1
        else:
            self.i += 1  # single-character command, e.g. \{ or \,
        return self.s[start:self.i]

    def _raw_group(self) -> str:
        """Read a {...} group verbatim (for \\text)."""
        self._skip_space()
        if self.peek() != "{":
            raise ValueError(f"Expected '{{' at {self.i} in {self.s!r}")
        depth, start = 0, self.i + 1
        while self.i < len(self.s):
            ch = self.s[self.i]
            if ch == "{" and self.s[self.i - 1] != "\\":
                depth += 1
            elif ch == "}" and self.s[self.i - 1] != "\\":
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return self.s[start:self.i - 1].replace("\\_", "_").replace("\\%", "%")
            self.i += 1
        raise ValueError(f"Unbalanced braces in {self.s!r}")

    def _skip_space(self) -> None:
        while self.peek() == " ":
            self.i += 1

    def _arg(self) -> str:
        """One argument: a {group} or a single atom."""
        self._skip_space()
        if self.peek() == "{":
            self.i += 1
            body = self.expr(stop="}")
            self.i += 1
            return body
        return self._atom()

    def _atom(self) -> str:
        ch = self.peek()
        if ch == "{":
            self.i += 1
            body = self.expr(stop="}")
            self.i += 1
            return body
        if ch == "\\":
            name = self._command()
            if name == "frac":
                num, den = self._arg(), self._arg()
                return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"
            if name == "sqrt":
                body = self._arg()
                return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{body}</m:e></m:rad>'
            if name in ("text", "mathrm", "operatorname"):
                return _run(self._raw_group(), upright=True)
            if name == "sum":
                return self._nary("∑")
            if name == "underbrace":
                body = self._arg()
                brace = (f'<m:groupChr><m:groupChrPr><m:chr m:val="⏟"/><m:pos m:val="bot"/>'
                         f'<m:vertJc m:val="top"/></m:groupChrPr><m:e>{body}</m:e></m:groupChr>')
                self._skip_space()
                if self.peek() != "_":
                    return brace
                self.i += 1
                return f"<m:limLow><m:e>{brace}</m:e><m:lim>{self._arg()}</m:lim></m:limLow>"
            if name == "left":
                return self._delimited()
            if name in FUNCTIONS:
                return _run(name, upright=True)
            if name in SYMBOLS:
                return _run(SYMBOLS[name], upright=name in UPRIGHT_SYMBOLS)
            raise ValueError(f"Unsupported LaTeX command \\{name} in {self.s!r}")
        self.i += 1
        if ch.isdigit() or ch == ".":
            start = self.i - 1
            while self.peek().isdigit() or (self.peek() == "." and self.s[self.i + 1:self.i + 2].isdigit()):
                self.i += 1
            return _run(self.s[start:self.i], upright=True)
        if ch.isalpha():
            return _run(ch)
        return _run(TEXT_CHARS.get(ch, ch), upright=True)

    def _nary(self, char: str) -> str:
        sub = sup = ""
        while self.peek() in SCRIPT_CHARS:
            mark = self.s[self.i]
            self.i += 1
            if mark == "_":
                sub = self._arg()
            else:
                sup = self._arg()
        body = self._atom_with_scripts()
        hide = ('<m:subHide m:val="1"/>' if not sub else "") + ('<m:supHide m:val="1"/>' if not sup else "")
        return (
            f'<m:nary><m:naryPr><m:chr m:val="{char}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body}</m:e></m:nary>"
        )

    def _delimited(self) -> str:
        open_ch = self._delim_char()
        body = self.expr(stop="\\right")
        self.i += len("\\right")
        close_ch = self._delim_char()
        return (
            f'<m:d><m:dPr><m:begChr m:val="{escape(open_ch)}"/><m:endChr m:val="{escape(close_ch)}"/></m:dPr>'
            f"<m:e>{body}</m:e></m:d>"
        )

    def _delim_char(self) -> str:
        self._skip_space()
        if self.peek() == "\\":
            name = self._command()
            return {"{": "{", "}": "}", "|": "‖", "lbrace": "{", "rbrace": "}"}.get(name, name)
        ch = self.peek()
        self.i += 1
        return "" if ch == "." else ch

    def _atom_with_scripts(self) -> str:
        self._skip_space()
        base = self._atom()
        sub = sup = None
        while self.peek() in SCRIPT_CHARS:
            mark = self.s[self.i]
            self.i += 1
            if mark == "_":
                sub = self._arg()
            else:
                sup = self._arg()
        if sub is not None and sup is not None:
            return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
        if sub is not None:
            return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
        if sup is not None:
            return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
        return base

    def expr(self, stop: str = "") -> str:
        parts = []
        while self.i < len(self.s):
            if stop and self.s.startswith(stop, self.i):
                break
            if self.peek() == " ":
                self.i += 1
                continue
            parts.append(self._atom_with_scripts())
        return "".join(parts)


def latex_to_omml(latex: str) -> str:
    """Return the inner OMML of an <m:oMath> element for a LaTeX-subset string."""
    parser = _Parser(latex.strip())
    body = parser.expr()
    if parser.i != len(parser.s):
        raise ValueError(f"Unparsed LaTeX tail {parser.s[parser.i:]!r} in {latex!r}")
    return body


def add_math(paragraph, latex: str, display: bool = False) -> None:
    """Append a native Word equation to a python-docx paragraph."""
    math = f'<m:oMath xmlns:m="{M_NS}" xmlns:w="{W_NS}">{latex_to_omml(latex)}</m:oMath>'
    if display:
        math = f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}">{math}</m:oMathPara>'
    paragraph._p.append(parse_xml(math))
