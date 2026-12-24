import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from src.ocr.base import OCRResult
from src.ui.app import SAMPLE_DIR, create_app


class FakeOCR:
    def __init__(self, result: OCRResult) -> None:
        self.result = result

    def recognize(self, image_path: str) -> OCRResult:
        return self.result


def _png_data_url(color: str = "white") -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (120, 60), color).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _client(tmp_path, latex=r"x^2 + 3x - 5", confidence=0.95):
    ocr = FakeOCR(OCRResult(latex=latex, confidence=confidence, latency_ms=12.5))
    return TestClient(create_app(ocr=ocr, workdir=tmp_path))


def test_index_and_static_assets_are_served(tmp_path):
    client = _client(tmp_path)

    index = client.get("/")
    assert index.status_code == 200
    assert "Math2Code" in index.text
    assert "latexInput" in index.text
    assert client.get("/static/styles.css").status_code == 200
    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert "/api/translate" in app_js.text
    assert client.get("/static/vendor/tex-svg.js").status_code == 200


def test_analyze_image_runs_pipeline_and_serves_both_images(tmp_path):
    client = _client(tmp_path)
    data_url = _png_data_url("white")

    response = client.post(
        "/api/analyze",
        json={"filename": "printed_formula.png", "image_base64": data_url},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "SOLVED_LOCAL"
    assert body["ocr"]["latex"] == r"x^2 + 3x - 5"
    assert body["ocr"]["confidence"] == 0.95
    assert body["translation"]["success"] is True
    assert "def formula(x):" in body["translation"]["python_code"]
    assert body["translation"]["variables"] == ["x"]

    processed = client.get(body["processed_image_url"])
    assert processed.status_code == 200
    assert processed.headers["content-type"].startswith("image/png")
    with Image.open(io.BytesIO(processed.content)) as image:
        assert image.width > 0 and image.height > 0

    original = client.get(body["original_image_url"])
    assert original.status_code == 200
    assert original.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_editing_latex_regenerates_python_trough_translate_endpoint(tmp_path):
    client = _client(tmp_path)

    good = client.post("/api/translate", json={"latex": r"2x + 3"})
    assert good.status_code == 200
    body = good.json()
    assert body["success"] is True
    assert body["variables"] == ["x"]
    assert "def formula(x):" in body["python_code"]

    bad = client.post("/api/translate", json={"latex": "x^"})
    assert bad.status_code == 200
    assert bad.json()["success"] is False
    assert bad.json()["error"]


def test_needs_api_result_still_shows_editable_latex_for_correction(tmp_path):
    client = _client(tmp_path, latex=r"( 20-8 ) x 3+5")

    response = client.post(
        "/api/analyze",
        json={"filename": "guard.png", "image_base64": _png_data_url("white")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "NEED_API"
    assert body["failure_stage"] == "ocr_sanity_gate"
    assert body["translation"] is None
    assert body["ocr"]["latex"] == r"( 20-8 ) x 3+5"

    # The user can correct the misread multiplication sign in the UI.
    corrected = client.post("/api/translate", json={"latex": r"( 20 - 8 ) * 3 + 5"})
    assert corrected.json()["success"] is True
    assert "def formula():" in corrected.json()["python_code"]


def test_invalid_uploads_return_clear_client_errors(tmp_path):
    client = _client(tmp_path)

    bad_base64 = client.post(
        "/api/analyze",
        json={"filename": "x.png", "image_base64": "not valid base64!!"},
    )
    assert bad_base64.status_code == 400

    not_an_image = base64.b64encode(b"this is not an image").decode("ascii")
    bad_image = client.post(
        "/api/analyze",
        json={"filename": "x.png", "image_base64": not_an_image},
    )
    assert bad_image.status_code == 422

    assert client.get("/api/uploads/not-an-upload-id/processed").status_code == 404


def test_sample_endpoint_uses_benchmark_images_when_available(tmp_path):
    if not SAMPLE_DIR.exists():
        return
    client = _client(tmp_path)

    samples = client.get("/api/samples").json()["samples"]
    assert samples
    response = client.post(f"/api/samples/{samples[0]}/analyze")
    assert response.status_code == 200
    assert response.json()["status"] == "SOLVED_LOCAL"
