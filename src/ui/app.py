from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Literal
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.latex_to_python import TranslationResult, latex_to_python
from src.ocr.base import OCRProvider
from src.ocr.local_ocr import LocalFormulaOCR
from src.preprocess import preprocess_image
from src.router import MathRouter, RouterResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_DIR = PROJECT_ROOT / "eval" / "images" / "printed_simple"

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_LATEX_LENGTH = 5000
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class AnalyzeRequest(BaseModel):
    image_base64: str = Field(min_length=1)
    filename: str = "upload.png"


class TranslateRequest(BaseModel):
    latex: str = Field(default="", max_length=MAX_LATEX_LENGTH)


@dataclass
class _AppState:
    ocr: OCRProvider
    workdir: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    router: MathRouter = field(init=False)

    def __post_init__(self) -> None:
        self.router = MathRouter(self.ocr)
        self.workdir.mkdir(parents=True, exist_ok=True)


def _translation_payload(result: TranslationResult | None) -> dict | None:
    if result is None:
        return None
    return {
        "success": result.success,
        "python_code": result.python_code,
        "expression": result.expression,
        "variables": result.variables,
        "error": result.error,
    }


def _route_payload(result: RouterResult, upload_id: str) -> dict:
    return {
        "id": upload_id,
        "status": result.status,
        "failure_stage": result.failure_stage,
        "escalation_reason": result.escalation_reason,
        "ocr": {
            "latex": result.ocr.latex,
            "confidence": result.ocr.confidence,
            "latency_ms": result.ocr.latency_ms,
            "source": result.ocr.source,
            "error": result.ocr.error,
        },
        "translation": _translation_payload(result.translation),
        "original_image_url": f"/api/uploads/{upload_id}/original",
        "processed_image_url": f"/api/uploads/{upload_id}/processed",
    }


def _decode_upload(data: str) -> bytes:
    if "," in data and data.lstrip().startswith("data:"):
        data = data.split(",", 1)[1]
    data = re.sub(r"\s+", "", data)
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Image data is not valid base64.") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than the 15 MB limit.")
    return raw


def _run_analysis(
    state: _AppState, raw_image: bytes, filename: str
) -> dict:
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        extension = ".png"
    upload_id = uuid.uuid4().hex
    case_dir = state.workdir / upload_id
    case_dir.mkdir(parents=True, exist_ok=False)
    original_path = case_dir / f"original{extension}"
    processed_path = case_dir / "processed.png"
    original_path.write_bytes(raw_image)

    try:
        with state.lock:
            preprocess_image(original_path, processed_path)
            result = state.router.route(str(processed_path))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Could not read or process the image: {exc}"
        ) from exc
    except Exception as exc:  # cv2.error and other decoder failures
        raise HTTPException(
            status_code=422,
            detail=f"Could not read or process the image: {type(exc).__name__}: {exc}",
        ) from exc

    return _route_payload(result, upload_id)


def create_app(
    ocr: OCRProvider | None = None,
    workdir: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Math2Code",
        description="Printed formula → editable LaTeX → runnable Python",
        version="0.1.0",
    )
    state = _AppState(
        ocr=ocr if ocr is not None else LocalFormulaOCR(),
        workdir=Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="math2code_ui_")),
    )
    app.state.pipeline = state

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.post("/api/analyze")
    def analyze(request: AnalyzeRequest) -> dict:
        raw_image = _decode_upload(request.image_base64)
        return _run_analysis(state, raw_image, request.filename)

    @app.post("/api/translate")
    def translate(request: TranslateRequest) -> dict:
        return _translation_payload(latex_to_python(request.latex)) or {}

    @app.get("/api/samples")
    def list_samples() -> dict:
        if not SAMPLE_DIR.exists():
            return {"samples": []}
        names = sorted(path.name for path in SAMPLE_DIR.glob("*.png"))
        return {"samples": names[:12]}

    @app.post("/api/samples/{filename}/analyze")
    def analyze_sample(filename: str) -> dict:
        if Path(filename).name != filename or not filename.endswith(".png"):
            raise HTTPException(status_code=400, detail="Invalid sample filename.")
        sample_path = SAMPLE_DIR / filename
        if not sample_path.is_file():
            raise HTTPException(status_code=404, detail="Sample image not found.")
        return _run_analysis(state, sample_path.read_bytes(), filename)

    @app.get("/api/uploads/{upload_id}/{kind}")
    def get_upload(
        upload_id: str,
        kind: Literal["original", "processed"],
    ) -> FileResponse:
        if not _UPLOAD_ID_RE.fullmatch(upload_id):
            raise HTTPException(status_code=404, detail="Upload not found.")
        case_dir = (state.workdir / upload_id).resolve()
        if state.workdir.resolve() not in case_dir.parents or not case_dir.is_dir():
            raise HTTPException(status_code=404, detail="Upload not found.")
        if kind == "processed":
            path = case_dir / "processed.png"
            media_type = "image/png"
        else:
            originals = sorted(case_dir.glob("original.*"))
            if not originals:
                raise HTTPException(status_code=404, detail="Upload not found.")
            path = originals[0]
            media_type = None
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Upload not found.")
        return FileResponse(path, media_type=media_type)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("MATH2CODE_HOST", "127.0.0.1"),
        port=int(os.environ.get("MATH2CODE_PORT", "8000")),
    )
