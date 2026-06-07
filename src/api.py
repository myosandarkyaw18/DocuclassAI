#!/usr/bin/env python3
"""
DocuClassAI - REST API
FastAPI app that accepts PDF uploads and classifies planning documents.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

import numpy as np
import pymupdf
import pytesseract
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ----------------------------
# Config
# ----------------------------
BASE = Path(__file__).resolve().parent.parent
MODEL_DIR  = BASE / "outputs" / "weighted"
MAX_LENGTH = 256
MIN_PAGE_CHARS = 30

# ----------------------------
# Load model at startup
# ----------------------------
print(f"Loading model from: {MODEL_DIR}")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=True)
model     = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.eval()

id2label = model.config.id2label
label2id = model.config.label2id
print(f"Model loaded. {len(id2label)} document classes.")

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(
    title="DocuClassAI",
    description="UK Planning Document Classifier — classifies 26 types of planning documents.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Response models
# ----------------------------
class Prediction(BaseModel):
    label: str
    confidence: float

class ClassifyResponse(BaseModel):
    filename: str
    predicted_class: str
    confidence: float
    top3: List[Prediction]
    text_length: int
    used_ocr: bool
    ocr_pages: int
    total_pages: int


# ----------------------------
# Text extraction
# ----------------------------
def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, bool, int, int]:
    """Returning (text, used_ocr, ocr_pages, total_pages)"""
    used_ocr = False
    ocr_pages = 0
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(doc)
        page_texts = []
        for page in doc:
            t = page.get_text().strip()
            if len(t) < MIN_PAGE_CHARS:
                used_ocr = True
                ocr_pages += 1
                try:
                    pix = page.get_pixmap(dpi=200)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    page_texts.append(pytesseract.image_to_string(img))
                except Exception:
                    page_texts.append("")
            else:
                page_texts.append(t)
        full_text = "\n".join(page_texts).strip()
        return full_text, used_ocr, ocr_pages, total_pages
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {e}")


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"Page \d+ of \d+", "", text, flags=re.IGNORECASE)
    return text.strip().lower()


# ----------------------------
# Inference
# ----------------------------
def classify_text(text: str) -> tuple[str, float, list[Prediction]]:
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().numpy()

    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [
        Prediction(label=id2label[int(i)], confidence=round(float(probs[i]), 4))
        for i in top3_idx
    ]
    best_idx   = int(np.argmax(probs))
    best_label = id2label[best_idx]
    best_conf  = round(float(probs[best_idx]), 4)
    return best_label, best_conf, top3


# ----------------------------
# Endpoints
# ----------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.post("/classify", response_model=ClassifyResponse)
async def classify(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    pdf_bytes = await file.read()
    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    raw_text, used_ocr, ocr_pages, total_pages = extract_text_from_pdf(pdf_bytes)
    if not raw_text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from PDF.")
    cleaned = clean_text(raw_text)
    predicted_class, confidence, top3 = classify_text(cleaned)
    return ClassifyResponse(
        filename=file.filename,
        predicted_class=predicted_class,
        confidence=confidence,
        top3=top3,
        text_length=len(cleaned),
        used_ocr=used_ocr,
        ocr_pages=ocr_pages,
        total_pages=total_pages,
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": str(MODEL_DIR), "classes": len(id2label)}


@app.get("/classes")
def list_classes():
    return {"classes": sorted(id2label.values()), "total": len(id2label)}


# ----------------------------
# Web UI — White Minimal Theme
# ----------------------------
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>DocuClassAI</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #fafaf8;
    --white: #ffffff;
    --border: #e4e4e0;
    --border-dark: #c8c8c2;
    --text: #1a1a18;
    --muted: #8a8a84;
    --accent-light: #f0f0ec;
    --green: #2d6a4f;
    --green-bg: #f0f7f4;
    --red: #c0392b;
    --radius: 4px;
  }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'IBM Plex Mono', monospace;
    min-height: 100vh;
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: auto 1fr auto;
  }

  /* Header */
  header {
    grid-column: 1 / -1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 24px 48px;
    border-bottom: 1px solid var(--border);
    background: var(--white);
  }

  .logo {
    font-family: 'Playfair Display', serif;
    font-size: 1.45rem;
    font-weight: 600;
    letter-spacing: -0.3px;
  }

  .logo em { font-style: italic; color: var(--green); }

  .header-tag {
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    text-align: right;
    line-height: 1.7;
  }

  /* Panels */
  .left-panel {
    padding: 48px;
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 24px;
    background: var(--white);
  }

  .right-panel {
    padding: 48px;
    background: var(--bg);
    display: flex;
    flex-direction: column;
  }

  .section-label {
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 14px;
  }

  /* Drop zone */
  .drop-zone {
    border: 1px dashed var(--border-dark);
    border-radius: var(--radius);
    padding: 48px 24px;
    text-align: center;
    cursor: pointer;
    transition: all 0.15s;
    position: relative;
    background: var(--bg);
  }

  .drop-zone:hover, .drop-zone.dragover {
    border-color: var(--green);
    background: var(--green-bg);
  }

  .drop-zone input {
    position: absolute; inset: 0;
    opacity: 0; cursor: pointer;
    width: 100%; height: 100%;
  }

  .drop-icon { font-size: 1.8rem; display: block; margin-bottom: 14px; opacity: 0.35; }

  .drop-text { font-size: 0.75rem; color: var(--muted); line-height: 1.8; }
  .drop-text strong { color: var(--text); display: block; margin-bottom: 2px; }

  /* File chip */
  .file-chip {
    display: none;
    align-items: center;
    gap: 8px;
    padding: 10px 14px;
    background: var(--green-bg);
    border: 1px solid rgba(45,106,79,0.2);
    border-radius: var(--radius);
    font-size: 0.72rem;
    color: var(--green);
    word-break: break-all;
  }

  /* Button */
  .btn {
    padding: 13px 20px;
    background: var(--text);
    color: var(--white);
    border: none;
    border-radius: var(--radius);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    cursor: pointer;
    transition: opacity 0.15s;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
  }

  .btn:hover { opacity: 0.8; }
  .btn:disabled { opacity: 0.25; cursor: not-allowed; }

  .spinner {
    display: none;
    width: 13px; height: 13px;
    border: 1.5px solid rgba(255,255,255,0.25);
    border-top-color: white;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  .error-box {
    display: none;
    font-size: 0.72rem;
    color: var(--red);
    padding: 10px 14px;
    border: 1px solid rgba(192,57,43,0.2);
    background: rgba(192,57,43,0.04);
    border-radius: var(--radius);
  }

  /* Empty state */
  .empty-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    color: var(--muted);
    text-align: center;
  }

  .empty-icon { font-size: 2.5rem; opacity: 0.15; }
  .empty-hint { font-size: 0.72rem; line-height: 1.9; letter-spacing: 0.04em; }

  /* Result */
  .result {
    display: none;
    flex-direction: column;
    gap: 28px;
    animation: fadeUp 0.4s ease both;
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .result-header { padding-bottom: 24px; border-bottom: 1px solid var(--border); }

  .result-eyebrow {
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 8px;
  }

  .result-class {
    font-family: 'Playfair Display', serif;
    font-size: 1.9rem;
    font-weight: 600;
    color: var(--green);
    line-height: 1.2;
    letter-spacing: -0.3px;
  }

  /* Confidence */
  .conf-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
  }

  .conf-label {
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
  }

  .conf-num {
    font-size: 1.6rem;
    font-weight: 500;
    letter-spacing: -1px;
    color: var(--text);
  }

  .bar-bg { height: 2px; background: var(--border); border-radius: 1px; overflow: hidden; }

  .bar-fill {
    height: 100%;
    background: var(--green);
    border-radius: 1px;
    transition: width 1s cubic-bezier(0.16, 1, 0.3, 1);
    width: 0%;
  }

  /* Top 3 */
  .top3 { display: flex; flex-direction: column; }

  .top3-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.73rem;
  }

  .top3-row:last-child { border-bottom: none; }

  .top3-n { color: var(--muted); width: 16px; flex-shrink: 0; }
  .top3-name { flex: 1; color: var(--text); }
  .top3-row:first-child .top3-name { color: var(--green); font-weight: 500; }
  .top3-pct { color: var(--muted); }
  .top3-row:first-child .top3-pct { color: var(--green); }

  /* Meta */
  .meta {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
  }

  .meta-label {
    font-size: 0.62rem;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 4px;
  }

  .meta-val { font-size: 0.73rem; color: var(--text); word-break: break-all; }

  /* OCR Banner */
  .ocr-banner {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 14px 16px;
    border-radius: var(--radius);
    margin-top: 4px;
    font-size: 0.73rem;
    line-height: 1.6;
  }

  .ocr-ok {
    background: var(--green-bg);
    border: 1px solid rgba(45,106,79,0.25);
    border-left: 3px solid var(--green);
    color: #1a3d2b;
  }

  .ocr-warn {
    background: #fffbeb;
    border: 1px solid #f59e0b;
    border-left: 3px solid #f59e0b;
    color: #92400e;
  }

  .ocr-ok strong { color: var(--green); }
  .ocr-warn strong { color: #78350f; }
  .ocr-note { font-size: 0.68rem; opacity: 0.8; }

  /* Footer */
  footer {
    grid-column: 1 / -1;
    border-top: 1px solid var(--border);
    padding: 16px 48px;
    display: flex;
    justify-content: space-between;
    background: var(--white);
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.07em;
  }

  @media (max-width: 720px) {
    body { grid-template-columns: 1fr; }
    .left-panel { border-right: none; border-bottom: 1px solid var(--border); padding: 32px 24px; }
    .right-panel { padding: 32px 24px; min-height: 400px; }
    header, footer { padding-left: 24px; padding-right: 24px; }
    footer { flex-direction: column; gap: 6px; }
    .result-class { font-size: 1.4rem; }
    .meta { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>

<header>
  <div class="logo">Docu<em>Class</em>AI</div>
  <div class="header-tag">UK Planning Document Classifier<br/>26 Types · DistilBERT · 93.02% Accuracy</div>
</header>

<div class="left-panel">
  <div>
    <div class="section-label">Upload Document</div>
    <div class="drop-zone" id="dropZone">
      <input type="file" id="fileInput" accept=".pdf"/>
      <span class="drop-icon">↑</span>
      <div class="drop-text">
        <strong>Drop PDF here or click to browse</strong>
        Planning documents only · PDF format
      </div>
    </div>
  </div>

  <div class="file-chip" id="fileChip">
    <span>📎</span><span id="fileName"></span>
  </div>

  <div class="error-box" id="errorBox"></div>

  <button class="btn" id="classifyBtn" disabled onclick="classify()">
    <span id="btnText">Select a file first</span>
    <div class="spinner" id="spinner"></div>
  </button>
</div>

<div class="right-panel">
  <div class="empty-state" id="emptyState">
    <div class="empty-icon">□</div>
    <div class="empty-hint">Upload a planning document<br/>to see classification results</div>
  </div>

  <div class="result" id="resultCard">
    <div class="result-header">
      <div class="result-eyebrow">Predicted Document Type</div>
      <div class="result-class" id="resultClass"></div>
    </div>

    <div>
      <div class="conf-row">
        <span class="conf-label">Confidence</span>
        <span class="conf-num" id="confNum"></span>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
    </div>

    <div>
      <div class="section-label">Top 3 Predictions</div>
      <div class="top3" id="top3List"></div>
    </div>

    <div class="meta">
      <div>
        <div class="meta-label">File</div>
        <div class="meta-val" id="metaFile"></div>
      </div>
      <div>
        <div class="meta-label">Characters</div>
        <div class="meta-val" id="metaChars"></div>
      </div>
      <div>
        <div class="meta-label">Pages</div>
        <div class="meta-val" id="metaPages"></div>
      </div>
    </div>

    <div class="ocr-banner" id="ocrBanner" style="display:none">
      <div id="ocrDetail"></div>
    </div>
  </div>
</div>

<footer>
  <span>DocuClassAI v1.0 · 8,480 training documents · Macro F1 80.21%</span>
  <span>POST /classify · GET /classes · GET /docs</span>
</footer>

<script>
  const fileInput  = document.getElementById('fileInput');
  const dropZone   = document.getElementById('dropZone');
  const fileChip   = document.getElementById('fileChip');
  const fileName   = document.getElementById('fileName');
  const btn        = document.getElementById('classifyBtn');
  const btnText    = document.getElementById('btnText');
  const spinner    = document.getElementById('spinner');
  const errorBox   = document.getElementById('errorBox');
  const emptyState = document.getElementById('emptyState');
  const resultCard = document.getElementById('resultCard');

  let selectedFile = null;

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) selectFile(fileInput.files[0]);
  });

  dropZone.addEventListener('dragover', e => {
    e.preventDefault(); dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault(); dropZone.classList.remove('dragover');
    if (e.dataTransfer.files[0]) selectFile(e.dataTransfer.files[0]);
  });

  function selectFile(f) {
    if (!f.name.toLowerCase().endsWith('.pdf')) {
      showError('Please upload a PDF file.'); return;
    }
    selectedFile = f;
    fileName.textContent = f.name;
    fileChip.style.display = 'flex';
    btn.disabled = false;
    btnText.textContent = 'Classify Document';
    errorBox.style.display = 'none';
    resultCard.style.display = 'none';
    emptyState.style.display = 'flex';
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.style.display = 'block';
  }

  async function classify() {
    if (!selectedFile) return;
    btn.disabled = true;
    btnText.style.display = 'none';
    spinner.style.display = 'block';
    errorBox.style.display = 'none';

    const form = new FormData();
    form.append('file', selectedFile);

    try {
      const res  = await fetch('/classify', { method: 'POST', body: form });
      const data = await res.json();

      if (!res.ok) { showError(data.detail || 'Classification failed.'); return; }

      document.getElementById('resultClass').textContent =
        data.predicted_class.replace(/_/g, ' ');
      document.getElementById('confNum').textContent =
        (data.confidence * 100).toFixed(1) + '%';
      document.getElementById('barFill').style.width =
        (data.confidence * 100) + '%';
      document.getElementById('metaFile').textContent  = data.filename;
      document.getElementById('metaChars').textContent = data.text_length.toLocaleString();
      document.getElementById('metaPages').textContent =
        `${data.total_pages} page${data.total_pages !== 1 ? 's' : ''}`;

      const ocrBanner = document.getElementById('ocrBanner');
      const ocrDetail = document.getElementById('ocrDetail');
      if (data.used_ocr) {
        ocrBanner.className = 'ocr-banner ocr-warn';
        ocrDetail.innerHTML = `<strong>⚠ OCR Used</strong> — ${data.ocr_pages} of ${data.total_pages} page${data.total_pages !== 1 ? 's' : ''} were scanned/image-based.<br/><span class="ocr-note">Text was extracted via OCR. Results may be less accurate than digital PDFs.</span>`;
      } else {
        ocrBanner.className = 'ocr-banner ocr-ok';
        ocrDetail.innerHTML = `<strong>✓ No OCR Required</strong> — All ${data.total_pages} page${data.total_pages !== 1 ? 's' : ''} contained digital text.<br/><span class="ocr-note">Text extracted cleanly. Classification confidence is reliable.</span>`;
      }
      ocrBanner.style.display = 'flex';

      const list = document.getElementById('top3List');
      list.innerHTML = '';
      data.top3.forEach((p, i) => {
        const d = document.createElement('div');
        d.className = 'top3-row';
        d.innerHTML = `
          <span class="top3-n">${i + 1}</span>
          <span class="top3-name">${p.label.replace(/_/g, ' ')}</span>
          <span class="top3-pct">${(p.confidence * 100).toFixed(1)}%</span>`;
        list.appendChild(d);
      });

      emptyState.style.display = 'none';
      resultCard.style.display = 'flex';

    } catch(e) {
      showError('Network error. Is the server running?');
    } finally {
      btn.disabled = false;
      btnText.style.display = 'block';
      spinner.style.display = 'none';
      btnText.textContent = 'Classify Again';
    }
  }
</script>
</body>
</html>"""


# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)