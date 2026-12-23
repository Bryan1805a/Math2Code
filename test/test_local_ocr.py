import sys
import types

import pytest

from src.ocr.local_ocr import LocalFormulaOCR, normalize_formula_latex


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"1 0 2+5 9=", "102+59"),
        (r"0 . 5+0 . 3=", "0.5+0.3"),
        (r"1 2 . 5", "12.5"),
        (r"8 \times( 7-3 )=:", r"8 \times( 7-3 )"),
        (r"c=1-\cfrac{6(1-g)^2}{g} .", r"c=1-\frac{6(1-g)^2}{g}"),
        (
            r"f(q)=-\frac{1}{\operatorname{c o s h}^{2} q} ,",
            r"f(q)=-\frac{1}{\cosh^{2} q}",
        ),
        (
            r"\boldsymbol{x}^{N} + \boldsymbol{y}^{N} = \boldsymbol{z}^{N} .",
            r"x^{N} + y^{N} = z^{N}",
        ),
        (r"\protect v^{2}", r"v^{2}"),
        (r"\vert a \vert^{2}", r"| a |^{2}"),
        (r"K=\frac{(2c-1)}{4 \sqrt3 (1+c)}", r"K=\frac{(2c-1)}{4 \sqrt{3} (1+c)}"),
        (r"p=\frac{r}{s-r} \ .", r"p=\frac{r}{s-r}"),
        (r"L=\frac{1}{pc}\frac{1}{T} \, .", r"L=\frac{1}{pc}\frac{1}{T}"),
        (r"x^2 + 3x - 5", r"x^2 + 3x - 5"),
        (r"y = 2x + 3", r"y = 2x + 3"),
        ("   ", ""),
    ],
)
def test_normalize_formula_latex(raw, expected):
    assert normalize_formula_latex(raw) == expected


def _install_fake_backends(monkeypatch, providers, result):
    calls = {}

    class FakePix2Text:
        @classmethod
        def from_config(cls, device=None):
            calls["device"] = device
            return cls()

        def recognize_formula(self, image_path):
            return result

    fake_pix2text = types.ModuleType("pix2text")
    fake_pix2text.Pix2Text = FakePix2Text
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: providers
    monkeypatch.setitem(sys.modules, "pix2text", fake_pix2text)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    return calls


def test_local_ocr_uses_cpu_when_onnxruntime_has_no_cuda(monkeypatch):
    calls = _install_fake_backends(
        monkeypatch, ["CPUExecutionProvider"], {"text": "1 0+5=", "score": 0.9}
    )

    res = LocalFormulaOCR().recognize("dummy.png")

    assert calls["device"] == "cpu"
    assert res.latex == "10+5"
    assert res.confidence == 0.9
    assert res.error is None


def test_local_ocr_uses_cuda_when_onnxruntime_supports_it(monkeypatch):
    calls = _install_fake_backends(
        monkeypatch,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "8 - 5 =",
    )

    res = LocalFormulaOCR().recognize("dummy.png")

    assert calls["device"] == "cuda"
    assert res.latex == "8 - 5"


def test_local_ocr_reports_model_errors(monkeypatch):
    class BrokenPix2Text:
        @classmethod
        def from_config(cls, device=None):
            raise RuntimeError("model unavailable")

    fake_pix2text = types.ModuleType("pix2text")
    fake_pix2text.Pix2Text = BrokenPix2Text
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "pix2text", fake_pix2text)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    res = LocalFormulaOCR().recognize("dummy.png")

    assert res.error == "RuntimeError: model unavailable"
    assert res.latex == ""
