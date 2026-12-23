import argparse
from collections import Counter
import csv
from pathlib import Path
import re

import sympy
from sympy.parsing.latex import parse_latex

from src.ocr.local_ocr import LocalFormulaOCR
from src.preprocess import preprocess_image
from src.router import MathRouter

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def _compact_latex(text: str) -> str:
    """Return a canonical representation for LaTeX equality comparisons.

    OCR and the ground-truth labels spell the same operators differently
    (``\\times`` vs ``*``, ``\\div`` vs ``÷``), and may add redundant
    parentheses or spacing. For parseable formulas, compare the SymPy
    expression structure so those formatting differences do not count as
    recognition errors. Unparseable text falls back to a compact string.
    """
    stripped = text.strip().strip("$").strip()
    stripped = stripped.replace("−", "-").replace("–", "-")
    stripped = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", stripped)
    stripped = re.sub(r"\\(?:quad|qquad)(?![A-Za-z])", "", stripped)
    stripped = re.sub(r"\\[,;:!]", "", stripped)
    stripped = re.sub(r"\\times(?![A-Za-z])", "*", stripped)
    stripped = re.sub(r"\\(?:cdot|ast)(?![A-Za-z])", "*", stripped)
    stripped = re.sub(r"\\div(?![A-Za-z])", "/", stripped)
    stripped = (
        stripped.replace("×", "*")
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("÷", "/")
        .replace("~", "")
    )
    compact = re.sub(r"\s+", "", stripped)

    # SymPy's parser silently reads a standalone "x" between operands as
    # multiplication. That is an OCR bug the router escalates, so do not turn
    # it into an equivalent "*" expression here: keep the comparison honest.
    if re.search(r"(?<=[0-9)])\s+x\s+(?=[0-9(])", stripped):
        return compact

    try:
        # strict=True keeps malformed OCR from being silently "recovered".
        expression = parse_latex(compact, strict=True)
    except Exception:
        return compact
    return sympy.srepr(expression)


def load_labels(labels_path: Path) -> dict[str, str]:
    if not labels_path.exists():
        return {}
    labels: dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("filename") or "").strip()
            truth = (row.get("ground_truth_latex") or "").strip()
            if name and truth:
                labels[name] = truth
    return labels


def main() -> None:
    # Create argparse instance
    parser = argparse.ArgumentParser(description="Evaluate local Math2Code pipeline on image batch.")
    parser.add_argument("--images-dir", default="eval/images")
    parser.add_argument("--preprocessed-dir", default="eval/preprocessed")
    parser.add_argument("--labels", default="eval/labels.csv")
    parser.add_argument("--out", default="eval/results.csv")
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--no-preprocess", action="store_true")
    parser.add_argument(
        "--threshold",
        action="store_true",
        help="Opt in to adaptive thresholding (lower accuracy on the fixed handwritten set).",
    )
    parser.add_argument(
        "--no-threshold",
        action="store_true",
        help="Deprecated: grayscale is now the default; kept for backwards compatibility.",
    )
    parser.add_argument(
        "--no-auto-crop",
        action="store_true",
        help="Disable automatic cropping of sparse ink on near-white pages.",
    )
    parser.add_argument(
        "--pad-px",
        type=int,
        default=24,
        help="White border padding added around the preprocessed image.",
    )
    args = parser.parse_args()

    # Check image directory location
    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        raise SystemExit(f"Images directory not found: {images_dir}")

    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise SystemExit(f"No images found in {images_dir}")

    labels = load_labels(Path(args.labels))
    router = MathRouter(LocalFormulaOCR(), min_confidence=args.min_confidence)

    rows = []
    status_counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    labeled_total = 0
    exact_matches = 0

    for img_path in image_paths:
        # Check preprocess param
        if args.no_preprocess:
            target_path = img_path
        else:
            target_path = preprocess_image(
                img_path,
                Path(args.preprocessed_dir) / img_path.name,
                use_threshold=args.threshold and not args.no_threshold,
                pad_px=args.pad_px,
                auto_crop=not args.no_auto_crop,
            )

        # Routing to local OCR or API
        res = router.route(str(target_path))
        status_counts[res.status] += 1
        if res.failure_stage:
            stage_counts[res.failure_stage] += 1

        truth = labels.get(img_path.name, "")
        exact_match = ""
        if truth:
            labeled_total += 1
            is_match = _compact_latex(res.ocr.latex) == _compact_latex(truth)
            exact_match = str(is_match)
            if is_match:
                exact_matches += 1

        rows.append(
            {
                "filename": img_path.name,
                "status": res.status,
                "failure_stage": res.failure_stage or "",
                "escalation_reason": res.escalation_reason or "",
                "confidence": "" if res.ocr.confidence is None else f"{res.ocr.confidence:.3f}",
                "latency_ms": f"{res.ocr.latency_ms:.1f}",
                "predicted_latex": res.ocr.latex,
                "ground_truth_latex": truth,
                "exact_match": exact_match,
            }
        )
        print(f"[{res.status:12}] {img_path.name} -> {res.ocr.latex!r} ({res.failure_stage or 'ok'})")

    # Create result csv file
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = len(image_paths)
    solved = status_counts["SOLVED_LOCAL"]
    escalated = status_counts["NEED_API"]
    print("\n--- Evaluation Summary ---")
    print(f"Total:        {total}")
    print(f"SOLVED_LOCAL: {solved} ({solved / total:.0%})")
    print(f"NEED_API:     {escalated} ({escalated / total:.0%})")
    
    if stage_counts:
        print("Escalation breakdown:", dict(stage_counts))
    if labeled_total:
        print(f"Exact LaTeX match: {exact_matches}/{labeled_total} ({exact_matches / labeled_total:.0%})")
    print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
