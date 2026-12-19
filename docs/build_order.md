# Vertical Slice
## Milestone 1: The Working Skeleton
- Write a CLI or simple script where you hardcode a sample image's expected LaTeX string.
- Build Module 3 (latex_to_python) and Module 4 (ast.parse() validation).
- __Definition of done:__ Passing r"\frac{x^2 + 1}{y}" outputs a valid Python function and passes 10 unit tests covering basic arithmetic, roots, trig, and fractions.
## Milestone 2: Plug in Real Vision
- Add Module 2 (a pretrained image-to-LaTeX model) and a minimal preprocessor (just resize + grayscale).
- Wire Modules 1 → 2 → 3 → 4 together.
- __Definition of done:__ You can drop in a clean screenshot of a printed equation and get runnable Python out the other end.
## Milestone 3: Handle Real Paper Photos
- Improve Module 1 using real phone photos (perspective correction, adaptive thresholding, padding/margin normalization, cropping UI).
- Measure accuracy before and after each preprocessing tweak on your fixed test set—keep only the steps that actually improve accuracy.
## Milestone 4: Human-in-the-Loop UI
- Wrap the pipeline in a lightweight web UI (e.g., Streamlit, Gradio, or FastAPI + simple frontend).
- Show three columns side by side: cropped image, editable LaTeX box (rendered live), and generated Python code. Letting the user fix one misread symbol in LaTeX makes the app dramatically more useful in practice.