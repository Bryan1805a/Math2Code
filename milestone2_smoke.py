"""Milestone 2 smoke test: printed formula image -> runnable Python function.

Run with the project's Python environment:
    python milestone2_smoke.py
"""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from src.ocr.local_ocr import LocalFormulaOCR
from src.preprocess import preprocess_image
from src.router import MathRouter


SMOKE_IMAGE = Path("eval/images/printed_formula/ff0169838e.png")
INPUTS = {"g": 7}
EXPECTED_OUTPUT = 49.0


def main() -> None:
    if not SMOKE_IMAGE.exists():
        raise SystemExit(f"Smoke-test image not found: {SMOKE_IMAGE}")

    with TemporaryDirectory() as tmp:
        prepared = preprocess_image(SMOKE_IMAGE, Path(tmp) / SMOKE_IMAGE.name)
        result = MathRouter(LocalFormulaOCR()).route(str(prepared))

    print(f"OCR:         {result.ocr.latex}")
    print(f"Status:      {result.status}")
    print(f"Stage:       {result.failure_stage or 'ok'}")
    if result.status != "SOLVED_LOCAL" or result.translation is None or not result.translation.success:
        raise SystemExit(f"Expected SOLVED_LOCAL, got {result.status}: {result.escalation_reason}")

    code = result.translation.python_code
    print("Generated Python:")
    print(code)

    namespace: dict = {}
    exec(code, namespace)
    actual = namespace["formula"](**INPUTS)
    print(f"formula({', '.join(f'{k}={v}' for k, v in INPUTS.items())}) = {actual}")

    if not math.isclose(actual, EXPECTED_OUTPUT):
        raise SystemExit(f"Expected {EXPECTED_OUTPUT}, got {actual}")

    print(f"Milestone 2 smoke test passed: printed formula -> runnable Python = {EXPECTED_OUTPUT}.")


if __name__ == "__main__":
    main()
