from dataclasses import dataclass
import re
from typing import Literal

from src.latex_to_python import TranslationResult, latex_to_python
from src.ocr.base import OCRProvider, OCRResult

RouteStatus = Literal["SOLVED_LOCAL", "NEED_API"]


@dataclass
class RouterResult:
    status: RouteStatus
    ocr: OCRResult
    translation: TranslationResult | None = None
    failure_stage: str | None = None
    escalation_reason: str | None = None


def detect_ocr_anomalies(latex: str, max_length: int = 300) -> str | None:
    """Catch common autoregressive OCR hallucinations that SymPy might miss or stall on."""
    cleaned = latex.strip()
    if not cleaned:
        return "Empty OCR output."

    if len(cleaned) > max_length:
        return f"OCR output exceeds max length ({len(cleaned)} chars)."

    empty_patterns = [
        (r"\\frac\s*\{\s*\}", "Empty fraction numerator detected."),
        (r"\\frac\s*\{[^{}]*\}\s*\{\s*\}", "Empty fraction denominator detected."),
        (r"\\sqrt\s*\{\s*\}", "Empty square root detected."),
    ]
    for pattern, message in empty_patterns:
        if re.search(pattern, cleaned):
            return message

    # Autoregressive vision models sometimes loop on faint strokes or smudges.
    if re.search(r"(\\[a-zA-Z]+\{?)(?:\s*\1){4,}", cleaned):
        return "Repeated LaTeX command loop detected."
    if re.search(r"\b([a-zA-Z]+)(?:\s+\1){4,}\b", cleaned):
        return "Repeated token loop detected."

    # Formula OCR sometimes reads "×" as a standalone "x" (e.g. "(20-8) x 3+5").
    # Only flag it when whitespace isolates it between numeric/parenthesized
    # operands, so real algebra such as "2x + 3" or "2 x + 3" is left alone.
    if re.search(r"(?<=[0-9)])\s+x\s+(?=[0-9(])", cleaned):
        return "Standalone 'x' looks like a misread multiplication operator."

    return None


class MathRouter:
    """Local-first cascade router. Returns NEED_API when local checks fail."""

    def __init__(
        self,
        local_ocr: OCRProvider,
        min_confidence: float = 0.70,
        max_latex_length: int = 300,
    ) -> None:
        self.local_ocr = local_ocr
        self.min_confidence = min_confidence
        self.max_latex_length = max_latex_length

    def route(self, image_path: str) -> RouterResult:
        ocr_res = self.local_ocr.recognize(image_path)

        if ocr_res.error:
            return RouterResult(
                status="NEED_API",
                ocr=ocr_res,
                failure_stage="local_ocr_error",
                escalation_reason=ocr_res.error,
            )

        if ocr_res.confidence is not None and ocr_res.confidence < self.min_confidence:
            return RouterResult(
                status="NEED_API",
                ocr=ocr_res,
                failure_stage="low_confidence",
                escalation_reason=(
                    f"Confidence {ocr_res.confidence:.2f} below threshold {self.min_confidence:.2f}."
                ),
            )

        anomaly = detect_ocr_anomalies(ocr_res.latex, max_length=self.max_latex_length)
        if anomaly:
            return RouterResult(
                status="NEED_API",
                ocr=ocr_res,
                failure_stage="ocr_sanity_gate",
                escalation_reason=anomaly,
            )

        translation = latex_to_python(ocr_res.latex)
        if not translation.success:
            return RouterResult(
                status="NEED_API",
                ocr=ocr_res,
                translation=translation,
                failure_stage="translation_failed",
                escalation_reason=translation.error,
            )

        return RouterResult(
            status="SOLVED_LOCAL",
            ocr=ocr_res,
            translation=translation,
        )
