from dataclasses import dataclass, field
import re
import sympy
from sympy.core.relational import Relational
from sympy.logic.boolalg import Boolean
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError
from sympy.printing.pycode import pycode

from src.validator import validate_python_syntax


@dataclass
class TranslationResult:
    success: bool
    python_code: str | None = None
    expression: str | None = None
    variables: list[str] = field(default_factory=list)
    error: str | None = None


# Strip common math delimiters and surrounding whitespace.
def _normalize_latex(raw: str) -> str:
    cleaned = raw.strip()
    patterns = [
        (r"^\$\$(.*)\$\$$", r"\1"),
        (r"^\$(.*)\$$", r"\1"),
        (r"^\\\[(.*)\\\]$", r"\1"),
        (r"^\\\((.*)\\\)$", r"\1"),
    ]
    for pattern, repl in patterns:
        cleaned = re.sub(pattern, repl, cleaned, flags=re.DOTALL).strip()

    # \left/\right only control delimiter sizing, so they are noise for parsing.
    cleaned = re.sub(r"\\(left|right)\s*", "", cleaned)

    return cleaned


# Catch unclosed or extra curly braces early (a common OCR failure).
def _has_balanced_braces(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


# Convert a LaTeX formula string into a standalone Python function.
def latex_to_python(latex: str, func_name: str = "formula") -> TranslationResult:
    cleaned = _normalize_latex(latex)

    if not cleaned:
        return TranslationResult(success=False, error="Input LaTeX is empty.")

    if not _has_balanced_braces(cleaned):
        return TranslationResult(success=False, error="Unbalanced curly braces in LaTeX.")

    try:
        # strict=True is required: the ANTLR backend otherwise silently recovers
        # from malformed input (e.g. "x^" is parsed as just "x") instead of
        # raising LaTeXParsingError.
        parsed = parse_latex(cleaned, strict=True)
    except (LaTeXParsingError, SyntaxError, ValueError, TypeError) as exc:
        return TranslationResult(success=False, error=f"Failed to parse LaTeX: {exc}")

    # If the formula is an equation like y = x^2 + 1, use the right-hand side as the body.
    if isinstance(parsed, sympy.Equality):
        target_expr = parsed.rhs
    elif isinstance(parsed, (Relational, Boolean)):
        # Inequalities and non-equality relations are not equations we can turn
        # into a single Python expression; let the router escalate them.
        # Constant-only relations such as "81 \neq 9" are evaluated by SymPy to
        # BooleanTrue/BooleanFalse, so reject those results as well.
        return TranslationResult(
            success=False,
            error=(
                "Unsupported relational expression "
                f"({type(parsed).__name__}): only equations using '=' are supported."
            ),
        )
    else:
        target_expr = parsed

    variables = sorted(str(sym) for sym in target_expr.free_symbols)
    try:
        py_expr = pycode(target_expr)
    except Exception as exc:
        # SymPy can parse constructs that its Python printer cannot emit
        # (e.g. unevaluated integrals or sums). Escalate instead of crashing.
        return TranslationResult(
            success=False,
            variables=variables,
            error=f"Failed to generate Python for this expression: {type(exc).__name__}: {exc}",
        )

    args = ", ".join(variables)
    lines = []
    if "math." in py_expr:
        lines.append("import math")
        lines.append("")
    lines.append(f"def {func_name}({args}):")
    lines.append(f"    return {py_expr}")

    code = "\n".join(lines)

    # Check the valid python syntax
    validation = validate_python_syntax(code)
    if not validation.is_valid:
        return TranslationResult(
            success=False,
            expression=py_expr,
            variables=variables,
            error=f"Generated invalid Python: {validation.error}",
        )

    return TranslationResult(
        success=True,
        python_code=code,
        expression=py_expr,
        variables=variables,
    )
