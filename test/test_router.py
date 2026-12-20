from src.ocr.base import OCRResult
from src.router import MathRouter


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