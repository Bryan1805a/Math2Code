from dataclasses import dataclass
from typing import Protocol


@dataclass
class OCRResult:
    latex: str
    confidence: float | None = None  # 0.0-1.0 if the backend reports a score
    source: str = "local"            # "local" or "api"
    latency_ms: float = 0.0
    error: str | None = None


class OCRProvider(Protocol):
    def recognize(self, image_path: str) -> OCRResult:
        """Read a formula image and return structured OCRResult without crashing the batch."""
        ...