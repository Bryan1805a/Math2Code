# Math2Code

Turn a photo of a printed math formula into editable LaTeX and runnable Python.

The current scope is **printed formulas**. The pipeline is:

```text
image → preprocess (auto-crop, grayscale, padding) → local Pix2Text OCR
      → deterministic sanity/relational guards → SymPy → validated Python function
```

## Milestone 4 web UI

![Math2Code web UI](docs/ui_preview.png)

```powershell
python app.py
```

Then open <http://127.0.0.1:8000>. The first OCR request loads the local model, so
it can take several seconds; later requests are much faster.

The UI has three side-by-side panels:

1. **Cropped image** — the preprocessed image seen by OCR, with a toggle to view
   the original upload.
2. **Editable LaTeX** — OCR output in an editable textarea with a live MathJax
   preview. Editing it re-translates locally; OCR is not re-run.
3. **Generated Python** — the resulting `formula(...)` function, with a copy
   button. Invalid or unsupported LaTeX is shown as an error comment instead of
   code.

You can upload an image (click or drag-and-drop) or pick one of the first 12
curated printed benchmark samples from the dropdown.

### HTTP API

| Endpoint | Purpose |
|---|---|
| `POST /api/analyze` | JSON `{filename, image_base64}` → OCR, route, translation, image URLs |
| `POST /api/translate` | JSON `{latex}` → regenerated Python for edited LaTeX |
| `GET /api/samples` | Benchmark sample names |
| `POST /api/samples/{filename}/analyze` | Run the pipeline on a bundled sample |
| `GET /api/uploads/{id}/processed` | Preprocessed/cropped image |
| `GET /api/uploads/{id}/original` | Uploaded original image |

Docs are also available at `/docs` while the server is running.

## Development

Use the `Math2Code` conda environment (Python 3.13):

```powershell
python -m pytest -q
python milestone2_smoke.py
python eval_batch.py
```

Evaluation reports and preprocessing A/B results live under `eval/`.
