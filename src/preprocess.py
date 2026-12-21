from pathlib import Path
import cv2
import numpy as np


def _crop_white_margins(gray: np.ndarray, margin_px: int) -> np.ndarray:
    """Crop a mostly-white page down to its ink, keeping a white safety margin.

    Some clean printed datasets (im2latex) render a small formula in the middle
    of a full page. Formula OCR needs the formula to fill its input, so only
    auto-crop when the image really is a white page with sparse ink; ordinary
    phone photos with gray backgrounds are left untouched.
    """
    height, width = gray.shape
    near_white = gray >= 245
    if near_white.mean() < 0.90:
        return gray

    ink = gray < 220
    if not ink.any():
        return gray

    ys, xs = np.nonzero(ink)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    content_area = (x1 - x0) * (y1 - y0)
    if content_area > 0.25 * width * height:
        return gray

    crop = gray[y0:y1, x0:x1]
    return cv2.copyMakeBorder(
        crop,
        margin_px,
        margin_px,
        margin_px,
        margin_px,
        cv2.BORDER_CONSTANT,
        value=255,
    )


def preprocess_image(
    input_path: str | Path,
    output_path: str | Path,
    max_dim: int = 1200,
    use_threshold: bool = False,
    pad_px: int = 24,
    auto_crop: bool = True,
) -> Path:
    # Clean a raw formula photo (grayscale, resize, optional threshold, white border).
    # Thresholding stays opt-in: on the fixed handwritten set it reduced the
    # normalized OCR match rate from 56/60 (grayscale) to 51/60.
    in_path = Path(input_path)
    out_path = Path(output_path)

    # Check if image exists
    image = cv2.imread(str(in_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {in_path}")

    # Transform image to gray
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if auto_crop:
        gray = _crop_white_margins(gray, pad_px)

    # Cap resolution so adaptive threshold block size behaves consistently across cameras.
    height, width = gray.shape
    largest = max(height, width)
    if largest > max_dim:
        scale = max_dim / largest
        gray = cv2.resize(
            gray,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    # Apply Gaussian threshold to highlight the object
    if use_threshold:
        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=15,
        )

    # Padding prevents symbols near the photo edge (like minus signs or exponents) from clipping.
    gray = cv2.copyMakeBorder(
        gray,
        pad_px,
        pad_px,
        pad_px,
        pad_px,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), gray):
        raise OSError(f"Failed to write preprocessed image: {out_path}")

    return out_path
