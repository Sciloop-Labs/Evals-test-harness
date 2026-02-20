"""Answer scorer: compares extracted LaTeX answers to references.

Uses sympy.parsing.latex.parse_latex (preferred) with a manual-clean
fallback, plus normalized string comparison.
"""

import re
from sympy import simplify, sympify


# ---------------------------------------------------------------------------
# LaTeX normalisation
# ---------------------------------------------------------------------------

def _strip_verbal_artifacts(s: str) -> str:
    """Remove natural-language asides so only the mathematical content is compared.

    General heuristic: drop segments that look like prose (contain space and no
    LaTeX) while keeping math. No keyword list—works for direction phrases,
    units spelled out in words, "when viewed...", etc.

    - \\text{...}: remove when content has at least one space and no backslash
      (keeps \\text{eff}, \\text{cm}, \\text{m/s}).
    - (...): remove when content has at least one space and no backslash
      (keeps (R+r), (a+b)).
    - Trailing open parenthetical or trailing \\hat{...} (direction vector) is stripped.
    """
    if not s:
        return s

    # 1. Remove \text{...} where content looks like prose: has space and no backslash
    def replace_verbal_text(m: re.Match) -> str:
        content = m.group(1)
        if " " in content and "\\" not in content:
            return " "
        return m.group(0)

    s = re.sub(r"\\text\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", replace_verbal_text, s)

    # 2. Remove ( ... ) where content looks like prose: has space and no backslash
    while True:
        prev = s
        s = re.sub(
            r"\s*\(([^)\\]*)\)",
            lambda m: " " if (" " in m.group(1) and "\\" not in m.group(1)) else m.group(0),
            s,
        )
        if s == prev:
            break

    # 3. Trailing fragment: open paren with no closing, or trailing direction vector \hat{...}
    s = re.sub(r"\s*\([^)]*$", "", s)
    s = re.sub(r"\s*[±+]?\s*\\hat\s*\{(?:[^{}]|\{[^{}]*\})*\}\s*$", "", s)

    return re.sub(r"\s+", " ", s).strip()


def _normalize_latex(s: str) -> str:
    """Strip decorative LaTeX commands and normalise whitespace.

    This does NOT try to make the string parseable by sympy — it only
    removes presentational markup so that two semantically-identical
    strings become literally equal.
    """
    if not s:
        return ""
    # Strip inline-math delimiters ($...$, \(...\), \[...\])
    s = s.strip()
    if s.startswith('$') and s.endswith('$'):
        s = s[1:-1].strip()
    if s.startswith(r'\(') and s.endswith(r'\)'):
        s = s[2:-2].strip()
    if s.startswith(r'\[') and s.endswith(r'\]'):
        s = s[2:-2].strip()
    # \text{...}, \mathrm{...}, \operatorname{...}, \textbf{...}, \textit{...}
    s = re.sub(r'\\(?:text|mathrm|operatorname|textit|textbf|mathit)\s*\{([^}]*)\}', r'\1', s)
    # \left / \right delimiters
    s = re.sub(r'\\(?:left|right)\s*', '', s)
    # Spacing commands: \, \; \: \! \quad \qquad
    s = re.sub(r'\\[,;:!]', '', s)
    s = re.sub(r'\\q?quad\b', ' ', s)
    # \cdot / \times → *
    s = s.replace(r'\cdot', '*')
    s = s.replace(r'\times', '*')
    # \dfrac, \tfrac, \cfrac → \frac (mathematically identical)
    s = _normalize_frac_commands(s)
    # Display-math wrappers
    s = s.replace(r'\displaystyle', '')
    # Collapse whitespace and strip trailing punctuation
    s = re.sub(r'\s+', ' ', s).strip()
    s = s.rstrip('.,;')
    return s


# ---------------------------------------------------------------------------
# Symbolic comparison via parse_latex (best) or manual clean (fallback)
# ---------------------------------------------------------------------------

def _normalize_frac_commands(s: str) -> str:
    """Convert \\dfrac, \\tfrac, \\cfrac to \\frac (mathematically identical)."""
    s = s.replace(r'\dfrac', r'\frac')
    s = s.replace(r'\tfrac', r'\frac')
    s = s.replace(r'\cfrac', r'\frac')
    return s


def _sympy_equiv(a: str, b: str) -> bool:
    """Return True if *a* and *b* are symbolically equivalent.

    Tries sympy.parsing.latex.parse_latex first; falls back to a
    hand-rolled clean → sympify pipeline.
    """
    if not a or not b:
        return False

    # Normalize fraction commands (\dfrac, \tfrac, \cfrac → \frac)
    a = _normalize_frac_commands(a)
    b = _normalize_frac_commands(b)

    # --- Attempt 1: parse_latex (handles \frac, \sqrt, \arctan, …) --------
    try:
        from sympy.parsing.latex import parse_latex
        pa = parse_latex(a)
        pb = parse_latex(b)
        if simplify(pa - pb) == 0:
            return True
    except Exception:
        pass

    # --- Attempt 2: manual clean + sympify ---------------------------------
    try:
        ca = _manual_clean(a)
        cb = _manual_clean(b)
        if not ca or not cb:
            return False
        ea = sympify(ca)
        eb = sympify(cb)
        if simplify(ea - eb) == 0:
            return True
    except Exception:
        pass

    return False


_FRAC_RE = re.compile(r'\\frac\s*')

def _extract_brace_group(s: str, pos: int) -> tuple[str, int]:
    """Extract content of a {...} group starting at *pos* (the '{').

    Returns (content, index_after_closing_brace).
    Raises ValueError if *pos* doesn't point to '{'.
    """
    if pos >= len(s) or s[pos] != '{':
        raise ValueError("expected '{'")
    depth = 1
    i = pos + 1
    while i < len(s) and depth > 0:
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
        i += 1
    return s[pos + 1 : i - 1], i


def _manual_clean(expr: str) -> str:
    """Best-effort conversion of LaTeX to a sympify-parseable string."""
    if not expr:
        return ""
    expr = _normalize_latex(expr)

    # --- \frac{a}{b} → (a)/(b)  (supports nesting) -----------------------
    while r'\frac' in expr:
        m = _FRAC_RE.search(expr)
        if not m:
            break
        rest = expr[m.end():]
        if not rest.startswith('{'):
            break
        try:
            num, after_num = _extract_brace_group(rest, 0)
            rest2 = rest[after_num:]
            if not rest2.startswith('{'):
                break
            den, after_den = _extract_brace_group(rest2, 0)
            replacement = f'({num})/({den})'
            expr = expr[: m.start()] + replacement + rest2[after_den:]
        except ValueError:
            break

    # --- \sqrt[n]{x} → (x)**(1/(n));  \sqrt{x} → sqrt(x) ----------------
    expr = re.sub(r'\\sqrt\[([^\]]+)\]\{([^}]*)\}', r'(\2)**(1/(\1))', expr)
    expr = re.sub(r'\\sqrt\{([^}]*)\}', r'sqrt(\1)', expr)

    # --- Greek letters & common symbols -----------------------------------
    _greek = [
        'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta',
        'theta', 'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi',
        'pi', 'rho', 'sigma', 'tau', 'upsilon', 'phi', 'chi', 'psi', 'omega',
        'Gamma', 'Delta', 'Theta', 'Lambda', 'Xi', 'Pi', 'Sigma',
        'Upsilon', 'Phi', 'Psi', 'Omega',
    ]
    for g in _greek:
        expr = expr.replace(f'\\{g}', g)

    # Common functions
    expr = expr.replace(r'\arctan', 'atan')
    expr = expr.replace(r'\arcsin', 'asin')
    expr = expr.replace(r'\arccos', 'acos')
    expr = expr.replace(r'\sin', 'sin')
    expr = expr.replace(r'\cos', 'cos')
    expr = expr.replace(r'\tan', 'tan')
    expr = expr.replace(r'\ln', 'log')
    expr = expr.replace(r'\log', 'log')
    expr = expr.replace(r'\exp', 'exp')

    # Remaining braces → parens
    expr = expr.replace('{', '(')
    expr = expr.replace('}', ')')

    return expr.strip()


# ---------------------------------------------------------------------------
# Normalised string comparison
# ---------------------------------------------------------------------------

def _strings_match(a: str, b: str) -> bool:
    """Normalise and compare two LaTeX strings."""
    if not a or not b:
        return False
    an = _normalize_latex(a).replace(' ', '')
    bn = _normalize_latex(b).replace(' ', '')
    return an == bn and an != ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_answer(text: str) -> str | None:
    """Extract final answer from model output."""
    match = re.search(r'\\boxed\{([^}]+)\}', text)
    if match:
        return match.group(1)
    for line in reversed(text.strip().split('\n')):
        line = line.strip()
        if line and not line.startswith('%'):
            return line
    return None


def check_equivalence(answer: str, reference: str) -> bool:
    """Check if two LaTeX expressions are mathematically equivalent.

    Handles:
    * Direct symbolic / string comparison.
    * Equation-form answers: if either side contains '=', the RHS is
      also tried against the other (so ``\\frac{k}{2}`` matches
      ``k_{eff} = \\frac{k}{2}``).
    """
    if answer is None or reference is None:
        return False

    # Strip verbal asides (e.g. "when viewed counter clockwise") so sympy isn't thrown off
    a_clean = _strip_verbal_artifacts(answer)
    r_clean = _strip_verbal_artifacts(reference)
    # Normalise so dollar signs, \text{}, etc. are gone before we split on '='
    a_norm = _normalize_latex(a_clean)
    r_norm = _normalize_latex(r_clean)

    def _variants(s: str) -> list[str]:
        parts = [s]
        if '=' in s:
            parts.append(s.split('=', 1)[1].strip())
        return parts

    a_variants = _variants(a_norm)
    r_variants = _variants(r_norm)

    for av in a_variants:
        for rv in r_variants:
            if _strings_match(av, rv):
                return True
            if _sympy_equiv(av, rv):
                return True
    return False


def check_equivalence_list(
    extracted_answers: list[str] | None,
    reference_answers: list[str],
) -> bool:
    """Check whether extracted list matches reference list (same length, pairwise equivalent)."""
    if reference_answers is None or len(reference_answers) == 0:
        return False
    if extracted_answers is None or len(extracted_answers) != len(reference_answers):
        return False
    return all(
        check_equivalence(a, r)
        for a, r in zip(extracted_answers, reference_answers)
    )
