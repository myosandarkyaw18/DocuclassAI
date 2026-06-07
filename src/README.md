# DocuClassAI: Lightweight Document Classifier for UK Planning Applications

**Author:** Myo Sandar Kyaw (Student ID: 720096577)
**Module:** ECM3401 Individual Project
**University:** University of Exeter
**Supervisor:** Dr Zeliang Wang
**Industry partner:** IEG4 / Agile Applications

---

## Project Overview

DocuClassAI is an on-premise, GDPR-compliant document classification system for UK planning applications. It automatically classifies planning documents into 26 canonical types using a fine-tuned DistilBERT model, replacing the slow manual triage currently performed by planning officers.

The deployed model achieves **93.02% accuracy** and **80.21% Macro F1** on a 1,060-document held-out test set, exceeding the project's success threshold of 70% Macro F1 by 10.21 percentage points. The system runs entirely on-premise with no commercial API dependency.

---

## Headline Results

| Metric | Value |
| :--- | :--- |
| Test accuracy | 93.02% |
| Test Macro F1 | 80.21% |
| Number of classes | 26 |
| Test set size | 1,060 documents |
| Training set size | 8,480 documents |
| Class imbalance ratio | 188:1 (largest:smallest) |
| Model checkpoint size | 255 MB |
| Average single-document inference latency | 0.049 s |
| Model load time | 0.11 s |
| Peak memory (batch inference) | 666 MB |

The deployed weighted model improves Macro F1 by **+7.36 percentage points** over an unweighted baseline (72.85% → 80.21%) and recovers three minority classes that the baseline failed to predict at all (F1 = 0.000).

---

## Project Structure

```
DocuClassAI/
├── src/
│   ├── explore.py                  # Stage 1: Explore raw dataset folders
│   ├── text_extract.py             # Stage 2: Extract text from PDFs (PyMuPDF + OCR)
│   ├── category.py                 # Stage 3: Per-category extraction statistics
│   ├── canonicalize_metadata.py    # Stage 4: Map raw folder names → canonical labels
│   ├── documents_csv.py            # Stage 5: Build train / val / test splits
│   ├── weighted_train.py           # Stage 6: Train DistilBERT (weighted loss — main model)
│   ├── train_baseline.py           # Stage 6 (baseline comparison)
│   ├── evaluate.py                 # Stage 7: Evaluate trained model on test set
│   ├── api.py                      # Stage 8: FastAPI REST API + Web UI
│   ├── inference_time.py           # Benchmark inference latency and memory
│   ├── matrix_confusion.py         # Generate confusion matrix figure
│   ├── plot_class_weights.py       # Visualise inverse-frequency class weights
│   ├── traditional_baseline.py     # TF-IDF baselines (LR, SVM, Random Forest)
│   └── classanalyzer.py            # Early dataset exploration (optional)
├── extracted_texts/
│   └── splits/
│       ├── train.csv               # Stratified training set
│       ├── val.csv                 # Stratified validation set
│       └── test.csv                # Stratified test set
├── outputs/
│   ├── weighted/                   # Trained DistilBERT (weighted) — primary model
│   ├── evaluation_results.txt      # Per-class precision / recall / F1
│   ├── confusion_matrix.png        # Confusion matrix figure
│   ├── class_distribution.png      # Class distribution figure
│   └── class_weights.png           # Class weights figure
├── sample_pdfs/                    # 5-10 sample PDFs for testing the API
├── taxonomy_v1.json                # Canonical 26-class taxonomy
├── label_mapping.csv               # Raw folder → canonical label mapping
├── README.md                       # This file
└── requirements.txt                # Python dependencies
```

---

## System Architecture

The system is a modular Python 3.12 pipeline composed of **eight sequential stages**, organised into three phases:

```
PREPROCESSING                    TRAINING                  DEPLOYMENT
────────────────                 ────────────              ────────────
1. explore.py             ──→    6. weighted_train.py ──→  8. api.py
2. text_extract.py               7. evaluate.py
3. category.py
4. canonicalize_metadata.py
5. documents_csv.py
```

Each stage emits structured outputs consumed by the next. Individual stages can be re-run independently — `text_extract.py`, for example, includes a resume mechanism that skips completed files.

---

## Trained Model Download

The trained DistilBERT Weighted model checkpoint (255 MB) is hosted separately due to the submission size limit.

📥 **Download link:** `<INSERT-ONEDRIVE-OR-GDRIVE-LINK-HERE>`

After downloading, place the extracted `weighted/` folder inside `outputs/` so the final path is:

---

## Setup

### Prerequisites

- Python 3.12 or higher
- macOS or Linux
- Tesseract OCR installed (system binary, not a Python package)

### Install Tesseract

**macOS:**
```bash
brew install tesseract
```

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

### Install Python dependencies

```bash
# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Verify the environment

```bash
python3 -c "
import torch, transformers, sklearn, pandas, fitz, fastapi
print('All imports successful')
print(f'PyTorch: {torch.__version__}')
print(f'Transformers: {transformers.__version__}')
"
```

---

## Quick Start (For Markers)

After downloading the trained model and installing dependencies, the following scripts can be run without the raw PDF corpus:

```bash
# 1. Profile inference latency on the test set (no disk writes)
python3 src/inference_time.py

# 2. Run full evaluation on the held-out test set
python3 src/evaluate.py

# 3. Start the REST API and Web UI
python3 src/api.py
# Then open http://localhost:8000 in your browser
# Drag any sample PDF from sample_pdfs/ onto the interface
```

The API returns a predicted document type, confidence score, top-3 candidate classes, page count, and an OCR transparency flag.

---

## Full Pipeline (Optional — Requires Raw Dataset)

The full pipeline can be re-run from scratch if the raw PDF corpus is available. Run each stage in order:

### Stage 1 — Explore raw dataset folders

```bash
python3 src/explore.py
```

Scans the `Train-v0/` directory, counts files per category, and reports per-folder statistics.

### Stage 2 — Extract text from PDFs

```bash
python3 src/text_extract.py
```

Extracts text using PyMuPDF, with per-page Tesseract OCR fallback for scanned pages. Saves `_cleaned.txt` files and `extraction_metadata.csv`. Supports resume if interrupted. Approximately 3-4 hours for the full corpus.

### Stage 3 — Analyse categories

```bash
python3 src/category.py
```

Groups by category, computes document count, average word count, and OCR rate per class.

### Stage 4 — Canonicalise labels

```bash
python3 src/canonicalize_metadata.py
```

Maps raw folder names to the 26 canonical labels using `taxonomy_v1.json` and `label_mapping.csv`.

### Stage 5 — Create train / val / test splits

```bash
python3 src/documents_csv.py
```

Creates stratified 80/10/10 splits → `train.csv`, `val.csv`, `test.csv`.

### Stage 6 — Train the model

```bash
# Primary deployed model (weighted)
python3 src/weighted_train.py

# Optional: train the unweighted baseline for comparison
python3 src/train_baseline.py
```

The weighted model trains for 3 epochs on the 8,480-document training set (~25 minutes on CPU).

### Stage 7 — Evaluate on the test set

```bash
# Evaluate the weighted model (default)
python3 src/evaluate.py

# Evaluate a specific model directory
python3 src/evaluate.py /path/to/model/directory
```

### Stage 8 — Run the REST API and Web UI

```bash
python3 src/api.py
```

Then open http://localhost:8000 in your browser.

---

## Auxiliary Scripts

| Script | Purpose |
| :--- | :--- |
| `traditional_baseline.py` | Trains TF-IDF + Logistic Regression / Linear SVM / Random Forest baselines for comparison |
| `matrix_confusion.py` | Generates the confusion matrix figure |
| `plot_class_weights.py` | Generates the inverse-frequency class weights bar chart |
| `inference_time.py` | Profiles inference latency and memory usage |
| `classanalyzer.py` | Diagnostic analysis of class distributions |

---

## Limitations

- **256-token input truncation.** DistilBERT processes only the first ~200 words of each document, which is the most likely cause of the 9-point Macro F1 gap against TF-IDF baselines that ingest the full document text.
- **Environmental Statement underprediction** (F1 = 0.222). Multi-topic documents structurally challenge the single-label classification setup.
- **Small test supports** for Coal Mining Risk Assessment (N=3), Affordable Housing Statement (N=3), and Lighting Assessment (N=5). F1 scores for these classes carry high statistical variance and should be interpreted as indicative rather than authoritative.
- **Peak batch memory exceeds 500 MB target.** Batch inference reaches 666 MB (single-document inference at 435 MB remains well within budget).

See the project's final report for full discussion of strengths and limitations.

---

## Citation

If you use or reference this work, please cite:

```
Kyaw, M. S. (2026). DocuClassAI: Lightweight Language Models for
Intelligent Planning Document Classification. Final-year individual
project, University of Exeter (ECM3401).
```



## Licence

This project is academic work submitted for assessment. Code is provided as-is for academic review. The training corpus is supplied under the data-sharing agreement with IEG4 and Agile Applications and is not redistributed.
