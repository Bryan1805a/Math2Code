import numpy as np
from PIL import Image, ImageDraw

from src.preprocess import _crop_white_margins, preprocess_image


def test_crops_sparse_ink_on_white_page_with_margin():
    gray = np.full((400, 300), 255, dtype=np.uint8)
    gray[190:210, 100:180] = 0  # a small formula on an otherwise blank page

    cropped = _crop_white_margins(gray, margin_px=10)

    assert cropped.shape == (20 + 20, 80 + 20)
    assert (cropped[:10] == 255).all()  # added white margin


def test_does_not_crop_non_white_photo():
    gray = np.full((100, 100), 200, dtype=np.uint8)
    gray[20:80, 20:80] = 0

    result = _crop_white_margins(gray, margin_px=10)

    assert result.shape == gray.shape


def test_does_not_crop_when_ink_fills_white_page():
    gray = np.full((100, 100), 255, dtype=np.uint8)
    gray[10:90, 10:90] = 0

    result = _crop_white_margins(gray, margin_px=10)

    assert result.shape == gray.shape


def test_default_preprocess_preserves_grayscale_instead_of_thresholding(tmp_path):
    # Gray (not near-white) background: auto-crop leaves it alone.
    page = Image.new("L", (160, 80), 210)
    draw = ImageDraw.Draw(page)
    draw.rectangle((30, 20, 130, 60), fill=120)  # mid-gray ink survives grayscale
    src = tmp_path / "photo.png"
    page.save(src)

    out = preprocess_image(src, tmp_path / "preprocessed.png")
    values = np.unique(np.array(Image.open(out).convert("L")))

    assert out.exists()
    assert len(values) > 2  # thresholding would leave only black and white


def test_adaptive_threshold_is_opt_in(tmp_path):
    page = Image.new("L", (160, 80), 210)
    ImageDraw.Draw(page).rectangle((30, 20, 130, 60), fill=120)
    src = tmp_path / "photo.png"
    page.save(src)

    out = preprocess_image(src, tmp_path / "thresholded.png", use_threshold=True)
    values = np.unique(np.array(Image.open(out).convert("L")))

    assert len(values) == 2
