(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const dropZone = $("dropZone");
  const fileInput = $("fileInput");
  const sampleSelect = $("sampleSelect");
  const processedImage = $("processedImage");
  const imagePlaceholder = $("imagePlaceholder");
  const fileName = $("fileName");
  const viewOriginalBtn = $("viewOriginalBtn");
  const ocrMeta = $("ocrMeta");
  const ocrTime = $("ocrTime");
  const ocrConfidence = $("ocrConfidence");
  const latexInput = $("latexInput");
  const latexPreview = $("latexPreview");
  const previewSpinner = $("previewSpinner");
  const codeOutput = $("codeOutput");
  const copyBtn = $("copyBtn");
  const translationDetail = $("translationDetail");
  const statusPill = $("statusPill");
  const statusPillText = $("statusPillText");
  const banner = $("banner");
  const bannerTitle = $("bannerTitle");
  const bannerDetail = $("bannerDetail");

  const state = {
    uploadId: null,
    originalUrl: null,
    processedUrl: null,
    showingOriginal: false,
    currentName: "",
    uploadSerial: 0,
    translationSerial: 0,
    previewSeq: 0,
    translateTimer: null,
    previewTimer: null,
    loadController: null,
  };

  const PLACEHOLDER_PREVIEW =
    '<span class="preview-placeholder">The live rendered formula appears here.</span>';
  const PLACEHOLDER_CODE = "# Upload a formula to generate a Python function.";
  const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

  function setStatus(kind, text) {
    statusPill.className = `status-pill ${kind}`;
    statusPillText.textContent = text;
  }

  function showBanner(kind, title, detail) {
    banner.className = `banner ${kind}`;
    bannerTitle.textContent = title;
    bannerDetail.textContent = detail || "";
  }

  function hideBanner() {
    banner.className = "banner hidden";
    bannerTitle.textContent = "";
    bannerDetail.textContent = "";
  }

  function commentOut(message) {
    return message
      .split("\n")
      .map((line) => `# ${line}`)
      .join("\n");
  }

  function renderLatexPreviewNow() {
    const latex = latexInput.value.trim();
    const seq = ++state.previewSeq;
    if (!latex) {
      latexPreview.innerHTML = PLACEHOLDER_PREVIEW;
      previewSpinner.hidden = true;
      return;
    }

    latexPreview.textContent = `$$${latex}$$`;
    const mathJax = window.MathJax;
    if (!mathJax || !mathJax.startup || !mathJax.startup.promise) {
      // If MathJax failed to load (for example, a blocked static file), at
      // least show the raw editable source instead of an empty preview.
      latexPreview.textContent = latex;
      latexPreview.classList.add("preview-error");
      return;
    }
    latexPreview.classList.remove("preview-error");
    previewSpinner.hidden = false;
    mathJax.startup.promise
      .then(() => {
        if (seq !== state.previewSeq) return null;
        mathJax.typesetClear([latexPreview]);
        return mathJax.typesetPromise([latexPreview]);
      })
      .catch((error) => {
        if (seq !== state.previewSeq) return;
        latexPreview.textContent = latex;
        latexPreview.classList.add("preview-error");
        console.warn("LaTeX preview failed", error);
      })
      .finally(() => {
        if (seq === state.previewSeq) previewSpinner.hidden = true;
      });
  }

  function schedulePreview() {
    clearTimeout(state.previewTimer);
    state.previewTimer = setTimeout(renderLatexPreviewNow, 100);
  }

  function translationSucceeded(result, fromEdit) {
    codeOutput.textContent = result.python_code || "";
    copyBtn.disabled = !result.python_code;
    translationDetail.classList.remove("error");
    if (result.variables && result.variables.length) {
      translationDetail.textContent = `defines formula(${result.variables.join(", ")})`;
    } else {
      translationDetail.textContent = "defines formula() — no input variables";
    }
    if (fromEdit) {
      setStatus("success", "Translated from edited LaTeX");
      showBanner(
        "success",
        "Edited LaTeX translated",
        "The Python function was regenerated locally from your corrected LaTeX."
      );
    }
  }

  function translationFailed(message, fromEdit) {
    codeOutput.textContent = `# No Python generated\n${commentOut(message)}`;
    copyBtn.disabled = true;
    translationDetail.classList.add("error");
    translationDetail.textContent = message;
    if (fromEdit) {
      setStatus("error", "Translation failed");
      showBanner("error", "Could not translate the edited LaTeX", message);
    }
  }

  function applyTranslation(result, fromEdit) {
    if (result && result.success) {
      translationSucceeded(result, fromEdit);
    } else if (result && result.error) {
      translationFailed(result.error, fromEdit);
    } else {
      translationFailed("No translation result was returned.", fromEdit);
    }
  }

  function setImageSource(url) {
    processedImage.src = url;
    processedImage.hidden = false;
    imagePlaceholder.hidden = true;
    viewOriginalBtn.hidden = false;
  }

  function applyResult(data) {
    state.uploadId = data.id;
    state.originalUrl = data.original_image_url;
    state.processedUrl = data.processed_image_url;
    state.showingOriginal = false;
    viewOriginalBtn.textContent = "View original";
    setImageSource(state.processedUrl);

    const ocr = data.ocr || {};
    ocrMeta.hidden = false;
    ocrTime.textContent = `${Number(ocr.latency_ms || 0).toFixed(0)} ms`;
    ocrConfidence.textContent =
      ocr.confidence === null || ocr.confidence === undefined
        ? "not reported"
        : Number(ocr.confidence).toFixed(3);

    latexInput.value = ocr.latex || "";
    state.translationSerial += 1;
    clearTimeout(state.translateTimer);
    renderLatexPreviewNow();

    const hasTranslation = data.translation !== null && data.translation !== undefined;
    if (data.status === "SOLVED_LOCAL" && data.translation && data.translation.success) {
      translationSucceeded(data.translation, false);
      setStatus("success", "SOLVED_LOCAL");
      hideBanner();
    } else {
      const message =
        (data.translation && data.translation.error) ||
        data.escalation_reason ||
        data.failure_stage ||
        "The local pipeline could not translate this formula.";
      translationFailed(message, false);
      setStatus("warning", data.status === "NEED_API" ? "NEED_API" : data.status || "Needs review");
      showBanner(
        "warning",
        `Escalated${data.failure_stage ? ` · ${data.failure_stage}` : ""}`,
        message
      );
    }

    if (!hasTranslation && ocr.latex) {
      // Keep the OCR text visible so the user can fix it in place.
      translationDetail.textContent =
        "Fix the LaTeX above to regenerate Python without re-running OCR.";
    }
  }

  async function readAsDataURL(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error || new Error("Could not read the file."));
      reader.readAsDataURL(file);
    });
  }

  async function analyzeRequest(url, payload) {
    const serial = ++state.uploadSerial;
    state.translationSerial += 1;
    clearTimeout(state.translateTimer);
    setStatus("busy", "Running local OCR…");
    hideBanner();
    translationDetail.classList.remove("error");
    translationDetail.textContent = "Analyzing image with local OCR…";
    copyBtn.disabled = true;

    try {
      const options = { method: "POST", headers: {} };
      if (payload !== undefined) {
        options.headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(payload);
      }
      const response = await fetch(url, options);
      let data = {};
      try {
        data = await response.json();
      } catch (_) {
        data = {};
      }
      if (serial !== state.uploadSerial) return;
      if (!response.ok) {
        const detail =
          typeof data.detail === "string"
            ? data.detail
            : "The server rejected the request.";
        throw new Error(detail);
      }
      applyResult(data);
    } catch (error) {
      if (serial !== state.uploadSerial) return;
      setStatus("error", "Analysis failed");
      showBanner("error", "Could not analyze the image", error.message || String(error));
      translationDetail.classList.add("error");
      translationDetail.textContent = error.message || String(error);
    }
  }

  async function analyzeFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("error", "Unsupported file");
      showBanner("error", "That file is not an image", "Choose a PNG, JPG, WEBP, or BMP formula image.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus("error", "Image too large");
      showBanner("error", "Image exceeds 15 MB", "Choose a smaller formula image.");
      return;
    }
    state.currentName = file.name;
    fileName.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
    sampleSelect.value = "";
    try {
      const dataUrl = await readAsDataURL(file);
      await analyzeRequest("/api/analyze", { image_base64: dataUrl, filename: file.name });
    } catch (error) {
      setStatus("error", "Could not read the file");
      showBanner("error", "Could not read the selected file", error.message || String(error));
    }
  }

  async function translateEditedLatex(latex) {
    const serial = ++state.translationSerial;
    translationDetail.classList.remove("error");
    translationDetail.textContent = "Translating edited LaTeX…";
    try {
      const response = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latex }),
      });
      let data = {};
      try {
        data = await response.json();
      } catch (_) {
        data = {};
      }
      if (serial !== state.translationSerial) return;
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : "Translation request failed.";
        throw new Error(detail);
      }
      applyTranslation(data, true);
    } catch (error) {
      if (serial !== state.translationSerial) return;
      translationFailed(error.message || String(error), true);
    }
  }

  function onLatexInput() {
    schedulePreview();
    clearTimeout(state.translateTimer);
    const latex = latexInput.value;
    if (!latex.trim()) {
      state.translationSerial += 1;
      codeOutput.textContent = PLACEHOLDER_CODE;
      copyBtn.disabled = true;
      translationDetail.classList.remove("error");
      translationDetail.textContent = "";
      setStatus("idle", state.uploadId ? "Waiting for LaTeX" : "Waiting for an image");
      hideBanner();
      return;
    }
    translationDetail.classList.remove("error");
    translationDetail.textContent = "Translating edited LaTeX…";
    state.translateTimer = setTimeout(() => translateEditedLatex(latex), 320);
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    analyzeFile(file);
    fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "dragend"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.remove("dragover");
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    analyzeFile(file);
  });

  latexInput.addEventListener("input", onLatexInput);

  viewOriginalBtn.addEventListener("click", () => {
    if (!state.originalUrl || !state.processedUrl) return;
    state.showingOriginal = !state.showingOriginal;
    processedImage.src = state.showingOriginal ? state.originalUrl : state.processedUrl;
    viewOriginalBtn.textContent = state.showingOriginal ? "View cropped" : "View original";
  });

  copyBtn.addEventListener("click", async () => {
    const text = codeOutput.textContent || "";
    if (!text || copyBtn.disabled) return;
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "Copied!";
    } catch (_) {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(codeOutput);
      selection.removeAllRanges();
      selection.addRange(range);
      copyBtn.textContent = "Selected";
    }
    setTimeout(() => {
      copyBtn.textContent = "Copy";
    }, 1500);
  });

  async function loadSamples() {
    try {
      const response = await fetch("/api/samples");
      if (!response.ok) return;
      const data = await response.json();
      (data.samples || []).forEach((name, index) => {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = `Sample ${String(index + 1).padStart(2, "0")} · ${name.replace(".png", "")}`;
        sampleSelect.appendChild(option);
      });
    } catch (_) {
      // Samples are a convenience only; uploading still works offline.
    }
  }

  sampleSelect.addEventListener("change", () => {
    const name = sampleSelect.value;
    if (!name) return;
    state.currentName = name;
    fileName.textContent = name;
    analyzeRequest(`/api/samples/${encodeURIComponent(name)}/analyze`);
  });

  // Initial state.
  renderLatexPreviewNow();
  loadSamples();
})();
