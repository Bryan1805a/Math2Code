import re
import time
from src.ocr.base import OCRResult


def normalize_formula_latex(latex: str) -> str:
    """Clean token-spacing and trailing punctuation artifacts from formula OCR.

    The recognition model emits multi-digit numbers one token at a time
    ("1 0 2") and decimals with spaces around the dot ("0 . 5"). It also reads
    the trailing "=" written on the worksheet, which is not part of the
    expression we want to translate.
    """
    text = latex.strip()
    if not text:
        return text

    # Join digits that the model separated: "1 0 2" -> "102".
    text = re.sub(r"(?<=\d)\s+(?=\d)", "", text)
    # Join decimals that the model separated: "0 . 5" -> "0.5".
    text = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text)
    # Drop a dangling equals sign (and stray punctuation after it): "3+4=" -> "3+4".
    text = re.sub(r"\s*=\s*[:;]?\s*$", "", text)
    return text.strip()


class LocalFormulaOCR:
    """Thin adapter around a local image-to-LaTeX backend (defaults to Pix2Text)."""

    def __init__(self) -> None:
        self._model = None

    @staticmethod
    def _preferred_device() -> str:
        # Pix2Text auto-selects 'cuda' whenever torch sees a GPU, but its ONNX
        # formula model needs onnxruntime's CUDAExecutionProvider. With the
        # CPU-only onnxruntime build that combination fails in model.to('cuda').
        try:
            import onnxruntime as ort
        except ImportError:
            return "cpu"
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
        return "cpu"

    def _load_model(self):
        if self._model is None:
            # Deferred import keeps module startup fast and offline unit tests dependency-free.
            from pix2text import Pix2Text

            self._model = Pix2Text.from_config(device=self._preferred_device())
        return self._model

    def recognize(self, image_path: str) -> OCRResult:
        start = time.perf_counter()
        try:
            model = self._load_model()
            raw = model.recognize_formula(image_path)
            latency_ms = (time.perf_counter() - start) * 1000.0

            # Handle both string and dict return shapes across library versions.
            if isinstance(raw, str):
                return OCRResult(
                    latex=normalize_formula_latex(raw),
                    confidence=None,
                    source="local",
                    latency_ms=latency_ms,
                )

            if isinstance(raw, dict):
                text = normalize_formula_latex(str(raw.get("text", "")))
                score = raw.get("score")
                conf = float(score) if isinstance(score, (int, float)) else None
                return OCRResult(latex=text, confidence=conf, source="local", latency_ms=latency_ms)

            return OCRResult(
                latex=normalize_formula_latex(str(raw)),
                confidence=None,
                source="local",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return OCRResult(
                latex="",
                confidence=None,
                source="local",
                latency_ms=latency_ms,
                error=f"{type(exc).__name__}: {exc}",
            )