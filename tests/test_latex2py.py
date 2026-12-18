"""Tests for the LaTeX -> Python translator.

Most tests check *meaning* rather than exact formatting: the generated Python is
evaluated and compared against the numerical value of the sympy expression.
A few exact-string tests pin down the formatting for common cases.
"""

import math

import pytest
from sympy.parsing.latex import parse_latex

from src.latex2py import TranslationError, evaluate, latex_to_python


# (latex, variables, expected value)
NUMERIC_CASES = [
    (r"\frac{x^2 + 1}{2}", {"x": 3}, 5.0),
    (r"\sqrt{x^2 + y^2}", {"x": 3, "y": 4}, 5.0),
    (r"\frac{1}{x} + x^2", {"x": 2}, 4.5),
    (r"\frac{x + y}{x - y}", {"x": 5, "y": 2}, 7 / 3),
    (r"\frac{1}{1 + \frac{1}{x}}", {"x": 2}, 2 / 3),
    (r"\sqrt[3]{x}", {"x": 27}, 3.0),
    (r"x^{y}", {"x": 2, "y": 10}, 1024.0),
    (r"2^{x + 1}", {"x": 3}, 16.0),
    (r"x^{-2}", {"x": 2}, 0.25),
    (r"\frac{2}{x}", {"x": 4}, 0.5),
    (r"-\frac{x}{2}", {"x": 3}, -1.5),
    (r"-x^2", {"x": 3}, -9.0),
    (r"2x + 1", {"x": 4}, 9.0),
    (r"3.5 x", {"x": 2}, 7.0),
    (r"\frac{3}{2} x", {"x": 4}, 6.0),
    (r"x - y - z", {"x": 10, "y": 3, "z": 2}, 5.0),
    (r"a - (b - c)", {"a": 10, "b": 3, "c": 2}, 9.0),
    (r"\left(x + 1\right)\left(x - 1\right)", {"x": 3}, 8.0),
    (r"\sin^2(x) + \cos^2(x)", {"x": 0.7}, 1.0),
    (r"\sin(2x)", {"x": 0.3}, math.sin(0.6)),
    (r"\ln(x)", {"x": math.e}, 1.0),
    (r"\log(x)", {"x": 100}, math.log(100)),
    (r"\log_{2}(x)", {"x": 8}, 3.0),
    (r"\exp(x)", {"x": 1}, math.e),
    (r"\exp(x) \ln(x)", {"x": 2}, math.exp(2) * math.log(2)),
    (r"e^{x}", {"x": 1}, math.e),
    (r"2\pi r", {"r": 2}, 4 * math.pi),
    (r"|x|", {"x": -3}, 3.0),
    (r"n!", {"n": 5}, 120.0),
    (r"\frac{\sin(x)}{\cos(x)}", {"x": 0.4}, math.tan(0.4)),
    (r"\alpha \beta + \gamma", {"alpha": 2, "beta": 3, "gamma": 1}, 7.0),
    (r"x_1 + x_2", {"x_1": 2, "x_2": 3}, 5.0),
    (r"\sqrt{\frac{x}{4}}", {"x": 9}, 1.5),
]


@pytest.mark.parametrize("latex, variables, expected", NUMERIC_CASES)
def test_generated_python_has_same_value_as_sympy(latex, variables, expected):
    code = latex_to_python(latex)
    # The code must be valid, self-contained Python syntax...
    compile(code, "<formula>", "eval")

    # ...and evaluating it gives the expected value...
    result = evaluate(latex, **variables)
    assert math.isclose(result, expected, rel_tol=1e-9, abs_tol=1e-9), code

    # ...which also matches sympy's own numeric evaluation.
    expr = parse_latex(latex)
    # sympy names x_1 as "x_{1}", and parse_latex may leave bare e/pi as
    # symbols, so normalize names and substitute math constants explicitly.
    symbols = {s.name.replace("{", "").replace("}", ""): s for s in expr.free_symbols}
    subs = {symbols[name]: value for name, value in variables.items()}
    for const_name, const_value in (("pi", math.pi), ("e", math.e)):
        if const_name in symbols:
            subs[symbols[const_name]] = const_value
    sympy_value = float(expr.evalf(subs=subs))
    assert math.isclose(result, sympy_value, rel_tol=1e-9, abs_tol=1e-9), code


@pytest.mark.parametrize(
    "latex, expected",
    [
        (r"\frac{x^2 + 1}{2}", "(x ** 2 + 1) / 2"),
        (r"\sqrt{x^2 + y^2}", "sqrt(x ** 2 + y ** 2)"),
        (r"\sqrt[3]{x}", "x ** (1 / 3)"),
        (r"x^{-1}", "1 / x"),
        (r"\frac{1}{2}", "1 / 2"),
        (r"x^{-2}", "1 / x ** 2"),
        (r"\frac{x}{2}", "x / 2"),
        (r"2\pi r", "2 * pi * r"),
        (r"\ln(x)", "log(x)"),
        (r"\log_{2}(x)", "log(x, 2)"),
        (r"x_1 + x_2", "x_1 + x_2"),
        (r"-x^2", "-x ** 2"),
        (r"a - (b - c)", "a - (b - c)"),
        (r"\sin^2(x)", "sin(x) ** 2"),
    ],
)
def test_readable_output_format(latex, expected):
    assert latex_to_python(latex) == expected


@pytest.mark.parametrize(
    "latex, message_part",
    [
        (r"x = 1", "equation"),
        (r"x < 1", "inequalit"),
        (r"\int_0^1 x dx", "integral"),
        (r"\frac{d}{dx} x^2", "derivative"),
        (r"\sqrt{-1}", "complex"),
        ("", "empty"),
        ("   ", "empty"),
        (r"\frac{1}{", "could not parse"),
    ],
)
def test_unsupported_input_raises_clear_error(latex, message_part):
    with pytest.raises(TranslationError, match=message_part):
        latex_to_python(latex)


def test_variable_named_e_overrides_eulers_number():
    assert evaluate(r"e + x", e=2.0, x=1.0) == 3.0
