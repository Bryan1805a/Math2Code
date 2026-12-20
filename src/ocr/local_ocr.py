import time
from src.ocr.base import OCRResult


class LocalFormulaOCR:
    """Thin adapter around a local image-to-LaTeX backend (defaults to Pix2Text)."""

    def __init__(self) -> None:
        self._model = None

    def _load_model(self):
        if self._model is None:
            # Deferred import keeps module startup fast and offline unit tests dependency-free.
            from pix2text import Pix2Text

            self._model = Pix2Text.from_config()
        return self._model

    def recognize(self, image_path: str) -> OCRResult:
        start = time.perf_counter()
        try:
            model = self._load_model()
            raw = model.recognize_formula(image_path)
            latency_ms = (time.perf_counter() - start) * 1000.0

            # Handle both string and dict return shapes across library versions.
            if isinstance(raw, str):
                return OCRResult(latex=raw, confidence=None, source="local", latency_ms=latency_ms)
            
            if isinstance(raw, dict):
                text = str(raw.get("text", ""))
                score = raw.get("score")
                conf = float(score) if isinstance(score, (int, float)) else None
                return OCRResult(latex=text, confidence=conf, source="local", latency_ms=latency_ms)

            return OCRResult(
                latex=str(raw),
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