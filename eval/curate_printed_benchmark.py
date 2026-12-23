"""Rebuild the curated "simple printed formula" benchmark from im2latex-100k.

The selection is intentionally frozen in ``SELECTED``: these are 60 formulas
from the official im2latex split lists whose constructs are supported by the
current translator and whose generated Python functions execute on positive
sample inputs. Source metadata (small text files) can be downloaded from
https://zenodo.org/records/56198; the full formula_images archive is also there.

Example:
    python eval/curate_printed_benchmark.py --meta-dir %TEMP%/m2c-im2latex-meta
"""

import argparse
import contextlib
import csv
import io
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.latex_to_python import latex_to_python  # noqa: E402


SELECTED = {
    "test": [
        "7ee433dd13", "794341e4e4", "4c96b3c985", "4d507ada4b",
        "766b5625d6", "2a82f6861b", "e9a97b12df", "3c58c5d035",
        "257e74d906", "512e355507", "79559d165f", "40cb3acddf",
        "3fea7f3d25", "48e95c1ac6",
    ],
    "validate": [
        "429f0aeb71", "13e27dbf53", "2fe9e7635b", "3cf51a505f",
        "6348058b9e",
    ],
    "train": [
        "70843d4753", "123345ae39", "364edecc30", "4ffe01adec",
        "3e3c9dca37", "75adc1aeb8", "53fe7129ad", "1ee6c289db",
        "5dc7b5fdee", "66776d5dda", "1d53f7df9f", "192f8e49aa",
        "5af5f78b8a", "3df2d041c3", "51ba71488c", "6fa64bbddc",
        "533f4427e6", "56f53e6325", "1dd5d34448", "43acb98267",
        "10ed0cfff8", "a54fd94d88", "1dbab026cb", "1adebb3199",
        "dccba2afc0", "55a5d7f80f", "4c55d78a7e", "3b4f411aa1",
        "73fbc1caf2", "531a8aa0b8", "7755edaee1", "5789dbab12",
        "1661cd5960", "66a075d2cf", "2f2f133f45", "22de00e72b",
        "6e91443b66", "48004121fc", "2f48f1e6c9", "24deee481d",
        "5ae6eb6e17",
    ],
}


def clean_ground_truth(raw: str) -> str:
    """Remove non-rendered labels/comments and sentence punctuation."""
    s = raw.replace("\t", " ")
    s = re.split(r"(?<!\\)%", s)[0]
    for pattern in [
        r"\\label\s*\{[^{}]*\}", r"\\tag\*?\s*\{[^{}]*\}",
        r"\\nonumber", r"\\notag", r"\\displaystyle",
        r"\\textstyle", r"\\scriptstyle",
    ]:
        s = re.sub(pattern, " ", s)
    for token in [r"\quad", r"\qquad", r"\,", r"\;", r"\:", r"\!", r"\ "]:
        s = s.replace(token, " ")
    s = re.sub(r"\s+", " ", s.replace("~", " ")).strip()
    return re.sub(r"[.,;:]+$", "", s).strip()


def category(formula: str, variables: list[str]) -> str:
    cats = []
    if re.search(r"\\(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh)", formula):
        cats.append("trig")
    if r"\sqrt" in formula:
        cats.append("root")
    if re.search(r"\\(?:frac|dfrac|tfrac)", formula):
        cats.append("fraction")
    if "^" in formula:
        cats.append("power")
    if "=" in formula:
        cats.append("equation")
    if not variables:
        cats.append("constant")
    return "/".join(cats) or "algebra"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-dir", type=Path, required=True)
    parser.add_argument(
        "--source-images", type=Path,
        default=Path.home() / "Downloads" / "formula_images",
    )
    parser.add_argument("--out-images", type=Path, default=ROOT / "eval/images/printed_simple")
    parser.add_argument("--out-labels", type=Path, default=ROOT / "eval/printed_simple_labels.csv")
    args = parser.parse_args()

    formula_lines = (args.meta_dir / "im2latex_formulas.lst").read_bytes().split(b"\n")
    indices: dict[str, int] = {}
    for split in ("train", "validate", "test"):
        for line in (args.meta_dir / f"im2latex_{split}.lst").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                indices[parts[1]] = int(parts[0])

    args.out_images.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("test", "validate", "train"):
        for hash_id in SELECTED[split]:
            raw = formula_lines[indices[hash_id]].decode("latin-1")
            formula = clean_ground_truth(raw)
            with contextlib.redirect_stdout(io.StringIO()):
                result = latex_to_python(formula)
            assert result.success, (hash_id, formula, result.error)
            shutil.copyfile(
                args.source_images / f"{hash_id}.png",
                args.out_images / f"{hash_id}.png",
            )
            rows.append({
                "filename": f"{hash_id}.png",
                "ground_truth_latex": formula,
                "category": category(formula, result.variables),
                "variables": " ".join(result.variables),
                "source_split": split,
                "source_index": indices[hash_id],
                "source_hash": hash_id,
                "source_raw_latex": raw,
            })

    with args.out_labels.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} images to {args.out_images} and labels to {args.out_labels}")


if __name__ == "__main__":
    main()
