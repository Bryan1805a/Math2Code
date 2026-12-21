import numpy as np

from src.preprocess import _crop_white_margins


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
