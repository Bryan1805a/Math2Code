import pytest

from src.ocr.base import OCRResult
from src.router import MathRouter, detect_ocr_anomalies


class FakeOCR:
    def __init__(self, result: OCRResult) -> None:
        self._result = result

    def recognize(self, image_path: str) -> OCRResult:
        return self._result


def test_valid_simple_formula_solves_locally():
    ocr = FakeOCR(OCRResult(latex=r"x^2 + 3x - 5", confidence=0.95))
    res = MathRouter(ocr, min_confidence=0.70).route("dummy.png")
    assert res.status == "SOLVED_LOCAL"
    assert res.translation is not None and res.translation.success
    assert res.failure_stage is None


def test_none_confidence_allowed_when_latex_is_valid():
    ocr = FakeOCR(OCRResult(latex=r"\frac{x + 1}{y}", confidence=None))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "SOLVED_LOCAL"


def test_low_confidence_escalates():
    ocr = FakeOCR(OCRResult(latex=r"x + 1", confidence=0.40))
    res = MathRouter(ocr, min_confidence=0.70).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "low_confidence"


def test_ocr_runtime_error_escalates():
    ocr = FakeOCR(OCRResult(latex="", error="RuntimeError: out of memory"))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "local_ocr_error"


def test_empty_ocr_output_escalates():
    ocr = FakeOCR(OCRResult(latex="   ", confidence=0.90))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "ocr_sanity_gate"


def test_empty_fraction_escalates():
    ocr = FakeOCR(OCRResult(latex=r"\frac{1}{}", confidence=0.95))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "ocr_sanity_gate"


def test_runaway_command_repetition_escalates():
    ocr = FakeOCR(OCRResult(latex=r"\sin \sin \sin \sin \sin x", confidence=0.95))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "ocr_sanity_gate"


def test_runaway_length_escalates():
    ocr = FakeOCR(OCRResult(latex="x + " * 100 + "1", confidence=0.95))
    res = MathRouter(ocr, max_latex_length=300).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "ocr_sanity_gate"


def test_unbalanced_braces_escalates():
    ocr = FakeOCR(OCRResult(latex=r"\frac{x + 1}{y", confidence=0.95))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "translation_failed"
    assert "Unbalanced" in (res.escalation_reason or "")


def test_sympy_parse_error_escalates():
    ocr = FakeOCR(OCRResult(latex=r"x^", confidence=0.95))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "translation_failed"


@pytest.mark.parametrize(
    "latex",
    [r"( 20-8 ) x 3+5", r"2 x 3", r"(2 + 3) x 4", r"2 x (3 + 4)"],
)
def test_standalone_x_as_multiplication_escalates(latex):
    ocr = FakeOCR(OCRResult(latex=latex, confidence=0.95))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "NEED_API"
    assert res.failure_stage == "ocr_sanity_gate"
    assert "multiplication" in (res.escalation_reason or "").lower()


@pytest.mark.parametrize(
    "latex",
    [r"2x + 3", r"2 x + 3", r"x^2 + 3x - 5", r"(x + 1)(x - 1)", r"y = 2x + 3"],
)
def test_real_algebra_with_x_is_not_flagged(latex):
    assert detect_ocr_anomalies(latex) is None


def test_real_algebra_with_x_still_solves_locally():
    ocr = FakeOCR(OCRResult(latex=r"2x + 3", confidence=0.95))
    res = MathRouter(ocr).route("dummy.png")
    assert res.status == "SOLVED_LOCAL"
    assert res.translation is not None and res.translation.success
