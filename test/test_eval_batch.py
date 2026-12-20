import pytest

from eval_batch import _compact_latex


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (r"6 \times 2", "6 * 2"),
        (r"9 \div 3", "9 ÷ 3"),
        (r"7 \cdot 4", r"7 \times 4"),
        (r"(8 - 5)", "8 - 5"),
        (r"( 8+4 ) \div2", "( 8 + 4 ) ÷ 2"),
        (r"\left( 10 \times2 \right)", "(10 * 2)"),
        (r"(20 \div 50) + 8", r"20 \div 50 + 8"),
        (r"3 + 4", "3+4"),
    ],
)
def test_compact_latex_treats_equivalent_notation_as_equal(left, right):
    assert _compact_latex(left) == _compact_latex(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (r"12-27", r"42-27"),
        (r"3 \cdot 6 + 2", "3.6 + 2"),
        (r"(9+1) \times (9-1)", r"(9+1) - (9-1)"),
        (r"7.2 \div 1.2", r"7.2 + 1.2"),
        (r"x^", "x"),
    ],
)
def test_compact_latex_keeps_different_expressions_unequal(left, right):
    assert _compact_latex(left) != _compact_latex(right)
