from pathlib import Path
import cv2


def preprocess_image(
    input_path: str | Path,
    output_path: str | Path,
    max_dim: int = 1200,
    use_threshold: bool = True,
    pad_px: int = 24,
) -> Path:
    # Clean a raw formula photo (grayscale, resize, optional threshold, white border).
    in_path = Path(input_path)
    out_path = Path(output_path)

    # Check if image exists
    image = cv2.imread(str(in_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {in_path}")

    # Transform image to gray
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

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