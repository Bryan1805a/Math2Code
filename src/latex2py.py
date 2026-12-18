"""Translate a LaTeX math expression into an equivalent Python expression.

This is the "back half" of Math2Code: once a formula recognizer produces LaTeX,
this module turns it into runnable Python. It is completely rule-based (no ML):

    LaTeX --(sympy.parsing.latex)--> sympy expression
          --(this module)----------> Python AST --(ast.unparse)--> code string

Examples
--------
>>> latex_to_python(r"\\frac{x^2 + 1}{2}")
'(x**2 + 1) / 2'
>>> latex_to_python(r"\\sqrt{x^2 + y^2}")
'sqrt(x**2 + y**2)'
>>> evaluate(r"\\frac{1}{2} x + 3", x=4)
5.0

The generated code uses function names from Python's ``math`` module (``sin``,
``cos``, ``sqrt``, ``log``, ...), ``**`` for powers, and ``pi`` / ``e`` for
constants. ``evaluate`` supplies those names automatically; if you paste the
output into your own script, import them (e.g. ``from math import *``) and
define your variables.

Scope: arithmetic expressions with + - * / **, parentheses, fractions, roots,
factorials, absolute values, standard functions (trig, log, exp, ...),
constants (pi, e), Greek letters, and subscripts.

Not yet supported (raises TranslationError): equations/inequalities, integrals,
derivatives, sums/products/limits, complex numbers, infinity, matrices.

Notes / conventions
-------------------
* The bare letter ``e`` is treated as Euler's number at evaluation time (like
  ``pi``). If a formula uses ``e`` as a variable, pass it explicitly:
  ``evaluate(latex, e=2.0)``.
* Division uses Python's true division, so results are floats.
"""

from __future__ import annotations

import argparse
import ast
import keyword
import math
import re
import sys
from typing import Any

from sympy import (
    Abs,
    Add,
    E,
    Expr,
    Float,
    Integer,
    Mul,
    Pow,
    Rational,
    Symbol,
    acos,
    acosh,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    ceiling,
    cos,
    cosh,
    exp,
    factorial,
    floor,
    log,
    pi,
    sin,
    sinh,
    tan,
    tanh,
)
from sympy.core.numbers import Exp1, ImaginaryUnit, NegativeInfinity, Infinity, NaN, Pi
from sympy.core.relational import Relational
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError

__all__ = [
    "MATH_NAMESPACE",
    "TranslationError",
    "evaluate",
    "latex_to_python",
]


class TranslationError(ValueError):
    """Raised when LaTeX cannot be parsed or cannot be represented in Python."""


# sympy function class -> name of the Python/math function we emit.
_FUNCTION_NAMES: dict[type, str] = {
    sin: "sin",
    cos: "cos",
    tan: "tan",
    asin: "asin",
    acos: "acos",
    atan: "atan",
    atan2: "atan2",
    sinh: "sinh",
    cosh: "cosh",
    tanh: "tanh",
    asinh: "asinh",
    acosh: "acosh",
    atanh: "atanh",
    exp: "exp",
    log: "log",
    Abs: "abs",
    factorial: "factorial",
    ceiling: "ceil",
    floor: "floor",
}

# Function/constant names used by generated code. Pass this (plus your
# variables) as the namespace when evaluating generated code yourself.
MATH_NAMESPACE: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "asinh": math.asinh,
    "acosh": math.acosh,
    "atanh": math.atanh,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "factorial": math.factorial,
    "ceil": math.ceil,
    "floor": math.floor,
    "pi": math.pi,
    "e": math.e,
}

# Sympy classes we recognize but deliberately do not translate.
_UNSUPPORTED_NAMES: dict[type, str] = {
    ImaginaryUnit: "complex numbers",
    NegativeInfinity: "infinity",
    Infinity: "infinity",
    NaN: "NaN",
}


def _python_name(symbol_name: str) -> str:
    """Turn a sympy symbol name into a valid Python identifier.

    ``x_{1}`` -> ``x_1``, ``\\alpha`` -> ``alpha``, and keywords get a suffix.
    """
    cleaned = symbol_name.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\W", "_", cleaned)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_"
    return cleaned


class _Emitter:
    """Recursively converts a sympy expression into a Python ``ast`` node."""

    def emit(self, expr: Expr) -> ast.expr:
        if isinstance(expr, Symbol):
            return ast.Name(id=_python_name(expr.name), ctx=ast.Load())

        if isinstance(expr, Pi):
            return ast.Name(id="pi", ctx=ast.Load())
        if isinstance(expr, Exp1):
            return ast.Name(id="e", ctx=ast.Load())

        if isinstance(expr, Integer):
            return ast.Constant(value=int(expr))

        if isinstance(expr, Rational):
            # Non-integer rational, e.g. Rational(3, 2). Emit a true division so
            # we keep full float precision and Python semantics.
            p, q = int(expr.p), int(expr.q)
            node: ast.expr = ast.BinOp(
                left=ast.Constant(value=abs(p)),
                op=ast.Div(),
                right=ast.Constant(value=q),
            )
            return ast.UnaryOp(op=ast.USub(), operand=node) if p < 0 else node

        if isinstance(expr, Float):
            return ast.Constant(value=float(expr))

        if isinstance(expr, Pow):
            return self._pow(expr)

        if isinstance(expr, Mul):
            return self._mul(expr)

        if isinstance(expr, Add):
            return self._add(expr)

        func_name = _FUNCTION_NAMES.get(expr.func)
        if func_name is not None:
            return self._call(expr, func_name)

        if isinstance(expr, Relational):
            raise TranslationError(
                "equations and inequalities are not supported yet; "
                "translate one side of the relation at a time"
            )

        unsupported = _UNSUPPORTED_NAMES.get(expr.func)
        if unsupported is None and expr.func.__name__ in {"Integral", "Derivative", "Limit", "Sum", "Product"}:
            unsupported = f"{expr.func.__name__.lower()}s"
        if unsupported is not None:
            raise TranslationError(f"{unsupported} are not supported yet")

        raise TranslationError(
            f"unsupported expression {expr!r} (type {type(expr).__name__})"
        )

    # -- composite expressions -------------------------------------------------

    def _pow(self, expr: Pow) -> ast.expr:
        base, exponent = expr.args

        # sqrt as a function call reads better than x ** (1 / 2).
        if exponent == Rational(1, 2):
            if base.is_number and base.is_negative:
                raise TranslationError("complex numbers are not supported yet")
            return self._call_node("sqrt", [base])

        # Negative exponents become division: x ** -2 -> 1 / x ** 2.
        if exponent.is_number and exponent.is_negative:
            positive = -exponent
            if positive == Rational(1, 2):
                denominator = self._call_node("sqrt", [base])
            elif positive == 1:
                denominator = self.emit(base)
            else:
                denominator = ast.BinOp(
                    left=self.emit(base),
                    op=ast.Pow(),
                    right=self.emit(positive),
                )
            return ast.BinOp(
                left=ast.Constant(value=1),
                op=ast.Div(),
                right=denominator,
            )

        return ast.BinOp(
            left=self.emit(base),
            op=ast.Pow(),
            right=self.emit(exponent),
        )

    def _mul(self, expr: Mul) -> ast.expr:
        """Split a product into numerator/denominator for readable output.

        sympy stores division as multiplication by a negative power, e.g.
        ``2 * x / y`` is ``Mul(2, x, Pow(y, -1))``. Rewriting that as
        ``2 * x / y`` instead of ``2 * x * y ** -1`` is much clearer.
        """
        coeff, rest = expr.as_coeff_Mul()
        negative = bool(coeff.is_negative)
        if negative:
            coeff = -coeff

        numerator: list[Expr] = []
        denominator: list[Expr] = []

        if coeff.is_Rational:
            p, q = int(coeff.p), int(coeff.q)
            if p != 1:
                numerator.append(Integer(p))
            if q != 1:
                denominator.append(Integer(q))
        elif coeff != 1:
            numerator.append(coeff)

        factors = rest.args if isinstance(rest, Mul) else ([] if rest == 1 else [rest])
        for factor in factors:
            if isinstance(factor, Pow) and factor.exp.is_number and factor.exp.is_negative:
                denominator.append(factor.base ** (-factor.exp))
            else:
                numerator.append(factor)

        node = self._product(numerator)
        if denominator:
            node = ast.BinOp(
                left=node,
                op=ast.Div(),
                right=self._product(denominator),
            )
        return ast.UnaryOp(op=ast.USub(), operand=node) if negative else node

    def _add(self, expr: Add) -> ast.expr:
        terms = expr.args
        node = self.emit(terms[0])
        for term in terms[1:]:
            if term.could_extract_minus_sign():
                node = ast.BinOp(left=node, op=ast.Sub(), right=self.emit(-term))
            else:
                node = ast.BinOp(left=node, op=ast.Add(), right=self.emit(term))
        return node

    # -- helpers ---------------------------------------------------------------

    def _product(self, factors: list[Expr]) -> ast.expr:
        if not factors:
            return ast.Constant(value=1)
        node = self.emit(factors[0])
        for factor in factors[1:]:
            node = ast.BinOp(left=node, op=ast.Mult(), right=self.emit(factor))
        return node

    def _call(self, expr: Expr, func_name: str) -> ast.expr:
        args = list(expr.args)
        # sympy represents natural log as log(x, E); emit log(x).
        if func_name == "log" and len(args) == 2 and args[1] == E:
            args = args[:1]
        return self._call_node(func_name, args)

    def _call_node(self, func_name: str, args: list[Expr]) -> ast.expr:
        return ast.Call(
            func=ast.Name(id=func_name, ctx=ast.Load()),
            args=[self.emit(arg) for arg in args],
            keywords=[],
        )


def latex_to_python(latex: str) -> str:
    """Convert a LaTeX math expression to a Python expression string.

    Raises
    ------
    TranslationError
        If the LaTeX is malformed or uses constructs outside the supported
        subset (see module docstring).
    """
    if not latex or not latex.strip():
        raise TranslationError("empty LaTeX input")

    try:
        expr = parse_latex(latex)
    except LaTeXParsingError as exc:
        raise TranslationError(f"could not parse LaTeX {latex!r}: {exc}") from exc
    except Exception as exc:  # sympy occasionally raises other errors on odd input
        raise TranslationError(f"could not parse LaTeX {latex!r}: {exc}") from exc

    try:
        tree = _Emitter().emit(expr)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except TranslationError:
        raise
    except Exception as exc:
        raise TranslationError(
            f"could not translate expression {expr!r}: {exc}"
        ) from exc


def evaluate(latex: str, /, **variables: float) -> float:
    """Translate LaTeX and evaluate it with the given variable values.

    >>> evaluate(r"\\sqrt{x^2 + y^2}", x=3, y=4)
    5.0
    """
    code = latex_to_python(latex)
    namespace: dict[str, Any] = {**MATH_NAMESPACE, **variables}
    return eval(code, {"__builtins__": {}}, namespace)  # noqa: S307 - generated code is our own AST output


def _parse_variable(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    try:
        return name.strip(), float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number in {text!r}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.latex2py",
        description="Translate a LaTeX math expression into Python code.",
    )
    parser.add_argument("latex", help=r"LaTeX expression, e.g. '\frac{x^2+1}{2}'")
    parser.add_argument(
        "-v",
        "--var",
        action="append",
        default=[],
        type=_parse_variable,
        metavar="NAME=VALUE",
        help="also evaluate the Python code with these variable values (repeatable)",
    )
    args = parser.parse_args(argv)

    try:
        code = latex_to_python(args.latex)
    except TranslationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(code)
    if args.var:
        try:
            value = evaluate(args.latex, **dict(args.var))
        except Exception as exc:
            print(f"error: could not evaluate: {exc}", file=sys.stderr)
            return 1
        print(f"= {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
