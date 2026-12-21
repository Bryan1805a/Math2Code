import math
import pytest

from src.latex_to_python import latex_to_python
from src.validator import validate_python_syntax


def test_simple_polynomial():
    res = latex_to_python(r"x^2 + 3x - 5")
    assert res.success is True
    assert res.variables == ["x"]
    assert "def formula(x):" in res.python_code


def test_fraction_and_multiple_variables():
    res = latex_to_python(r"\frac{x^2 + 1}{y}")
    assert res.success is True
    assert res.variables == ["x", "y"]
    assert validate_python_syntax(res.python_code).is_valid


def test_quadratic_formula_with_sqrt():
    res = latex_to_python(r"\frac{-b + \sqrt{b^2 - 4ac}}{2a}")
    assert res.success is True
    assert res.variables == ["a", "b", "c"]
    assert "import math" in res.python_code
    assert "math.sqrt" in res.python_code


def test_trig_function():
    res = latex_to_python(r"\sin(x) + \cos(x)")
    assert res.success is True
    assert res.variables == ["x"]
    assert "math.sin" in res.python_code
    assert "math.cos" in res.python_code


def test_equation_uses_rhs():
    res = latex_to_python(r"y = 2x + 3")
    assert res.success is True
    assert res.variables == ["x"]
    assert "def formula(x):" in res.python_code


def test_left_right_delimiters_are_ignored():
    res = latex_to_python(r"\left( 10 \times2 \right)-\left( 3 \times4 \right)")
    assert res.success is True
    assert res.error is None

    namespace = {}
    exec(res.python_code, namespace)
    assert namespace["formula"]() == 8


def test_strips_dollar_delimiters():
    res = latex_to_python(r"$$x + y$$")
    assert res.success is True
    assert res.variables == ["x", "y"]


def test_constant_expression():
    res = latex_to_python(r"2 + 3")
    assert res.success is True
    assert res.variables == []
    assert "def formula():" in res.python_code


def test_empty_input_fails():
    res = latex_to_python("   ")
    assert res.success is False
    assert res.error is not None


def test_unbalanced_braces_fails():
    res = latex_to_python(r"\frac{x + 1}{y")
    assert res.success is False
    assert "Unbalanced" in res.error


@pytest.mark.parametrize(
    "bad_latex",
    [
        r"x \neq 1",
        r"x < 1",
        r"x > 1",
        r"x \leq 1",
        r"x \geq 1",
        r"81 \neq9",
        r"2 < 3",
        r"2 \geq 3",
    ],
)
def test_non_equality_relations_are_rejected(bad_latex):
    res = latex_to_python(bad_latex)
    assert res.success is False
    assert "relation" in (res.error or "").lower()


def test_unprintable_sympy_expression_fails_without_crashing():
    res = latex_to_python(r"\int x dx")
    assert res.success is False
    assert "Failed to generate Python" in (res.error or "")


@pytest.mark.parametrize("bad_latex", [r"x^", r"x +"])
def test_malformed_latex_fails_instead_of_recovering(bad_latex):
    res = latex_to_python(bad_latex)
    assert res.success is False
    assert res.error is not None


def test_numerical_equivalence():
    res = latex_to_python(r"\frac{-b + \sqrt{b^2 - 4ac}}{2a}")
    assert res.success is True

    # Safe local execution strictly inside the unit test to verify math accuracy
    namespace = {}
    exec(res.python_code, namespace)
    actual = namespace["formula"](a=1, b=-5, c=6)
    assert math.isclose(actual, 3.0)
