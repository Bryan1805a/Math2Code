# The 4-Module Pipeline
┌──▶ Local OCR (Fast, Free) ──┐
[Photo] ─▶ Preprocess ─┤                             ├─▶ Router / Confidence Gate ─┐
                       └── (if low confidence/fail) ─┘                             │
                                      │                                            ▼
                                      ▼                                   LaTeX-to-Python
                           Cloud API (Mathpix / VLM) ───────────────────▶ (SymPy / Fallback)
                                                                                   │
                                                                                   ▼
                                                                           Validator & UI

## Modules
1. Preprocessing:
Clean the photo so the OCR model sees high-contrast math, not shadows or paper grain.
2. Formula OCR:
Read spatial 2D layout (fractions, matrices, subscripts) and emit a structured representation.
3. LaTeX-to-Python:
Translate mathematical notation into executable Python with explicit variable arguments.
4. Validator & UI:
Let the user review the LaTeX, verify the generated Python parses cleanly, and display the result.

# Core
- Module 2: Start with a pretrained open-source math OCR model (such as a Vision-Transformer-based image-to-LaTeX model like Pix2Tex / Texify / Nougat-style models) or a vision API.
- Module 3: Build Module 3 behind a simple interface. Start with sympy for deterministic math expressions (great for learning ASTs and parsing), and optionally add an LLM fallback for complex constructs (summations, piecewise functions, matrices) later.
- Running Generated Code: For v1, parsing with Python's built-in ast.parse() to verify syntax and either let the user copy it or evaluate purely symbolic expressions via SymPy's controlled evaluators.