#!/usr/bin/env python3
"""
DocuClassAI - Text Extraction Pipeline (Fixed Version)


- PyPDF2 with PyMuPDF (handles more PDF types)
- Better OCR fallback using Tesseract
- Handleing corrupted/double extension filenames (.pdf.pdf)
- Resume support (skips already extracted files)
"""

import os
import re
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pymupdf
import pytesseract
from PIL import Image


# ---------------------------
# Core extraction
# ---------------------------

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"Page \d+ of \d+", "", text, flags=re.IGNORECASE)
    return text.strip().lower()


def clean_filename(filename: str) -> str:
    """Fix corrupted (wrong) filenames like file.pdf.pdf or file-.pdf"""
    # Remove double .pdf extension
    filename = re.sub(r'\.pdf\.pdf$', '.pdf', filename, flags=re.IGNORECASE)
    # Remove trailing dash before .pdf
    filename = re.sub(r'-\.pdf$', '.pdf', filename, flags=re.IGNORECASE)
    # Remove trailing spaces before .pdf
    filename = re.sub(r'\s+\.pdf$', '.pdf', filename, flags=re.IGNORECASE)
    return filename


def extract_text_from_pdf(pdf_path: str, ocr_dpi: int = 300, min_page_chars: int = 30):
    """
    Extract text from PDF using PyMuPDF.
    Falls back to Tesseract OCR for pages with very little text.
    Returns: (raw_text, used_ocr: bool)
    """
    used_ocr = False
    try:
        # open the PDF document with PyMuPDF
        doc = pymupdf.open(pdf_path)
        page_texts = []
        # walking through every page in document
        for page in doc:
            t = page.get_text().strip()

            # If page text is basically empty, OCR that page
            if len(t) < min_page_chars:
                used_ocr = True
                try:
                    # ewndering the page to a pixmap at the requested DPI (higher= better OCR)
                    pix = page.get_pixmap(dpi=ocr_dpi)
                    # converting the pixmap into a PIL image that Teesseract understands
                    img = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
                    ocr_text = pytesseract.image_to_string(img)
                    page_texts.append(ocr_text)
                except Exception:
                    page_texts.append("")
            else:
                page_texts.append(t)
        # stiching all pages together with newlines between them
        full_text = "\n".join(page_texts).strip()
        return full_text, used_ocr
# cany failure to open or parse the PDf returns an empty result
    except Exception as e:
        return "", False


# ---------------------------
# File discovery
# ---------------------------

def find_all_pdfs(root_folder: str):
    root = Path(root_folder)
    pdfs = []
    for p in root.rglob("*.pdf"):
         # Storing the relative path  so that we can preserve the folder structure on output
        rel = p.relative_to(root)
        pdfs.append((str(p), str(rel)))
    return pdfs


# ---------------------------
# Single-file worker (for parallel)
# ---------------------------

def process_one(pdf_path: str, rel_path: str, output_folder: str):
    """
    Processing one PDF file.
    Returning a row dict for metadata CSV.
    """
    rel_dir = str(Path(rel_path).parent)
    category = rel_dir if rel_dir not in (".", "") else "root"

    # Fixing corrupted filename
    pdf_filename = Path(pdf_path).name
    clean_fname = clean_filename(pdf_filename)
    # mirroring the source folder structure inside the output directory
    out_subdir = Path(output_folder) / category
    out_subdir.mkdir(parents=True, exist_ok=True)
    
    out_txt   = out_subdir / clean_fname.replace(".pdf", ".txt")
    out_clean = out_subdir / clean_fname.replace(".pdf", "_cleaned.txt")

    # Resuming support: skip if output already exists and has content
    if out_clean.exists() and out_clean.stat().st_size > 50:
        return {
            "rel_path": rel_path,
            "category": category,
            "status": "skipped_exists",
            "chars": out_clean.stat().st_size,
            "used_ocr": "",
            "error": ""
        }
    # Run actual extraction
    raw_text, used_ocr = extract_text_from_pdf(pdf_path)

    if not raw_text.strip():
        return {
            "rel_path": rel_path,
            "category": category,
            "status": "failed",
            "chars": 0,
            "used_ocr": int(used_ocr),
            "error": "empty_text"
        }

    # Save raw + cleaned veriosn to disk
    out_txt.write_text(raw_text, encoding="utf-8", errors="ignore")
    out_clean.write_text(clean_text(raw_text), encoding="utf-8", errors="ignore")

    return {
        "rel_path": rel_path,
        "category": category,
        "status": "ok",
        "chars": len(raw_text),
        "used_ocr": int(used_ocr),
        "error": ""
    }


# ---------------------------
# Main
# ---------------------------

if __name__ == "__main__":
    # Set these two paths for your machine
    base_dir      = Path("/Users/myosandarkyaw/DocuClassAI")
    pdf_folder    = base_dir / "Train-v0"
    output_folder = base_dir / "extracted_texts"

    output_folder.mkdir(parents=True, exist_ok=True)

    print(f"Source: {pdf_folder}")
    print(f"Output: {output_folder}")
    # finding every PDF in the source tree
    pdf_files = find_all_pdfs(str(pdf_folder))
    print(f"Found {len(pdf_files)} PDF files")

    # Metadata CSV (append-safe)
    meta_path  = output_folder / "extraction_metadata.csv"
    write_header = not meta_path.exists()

    # Choosing workers (start small; OCR is heavy)
    max_workers = 4
    # Opening the metadata CSV for appending and stream rows as they finish
    with meta_path.open("a", newline="", encoding="utf-8") as meta_f:
        writer = csv.DictWriter(
            meta_f,
            fieldnames=["rel_path", "category", "status", "chars", "used_ocr", "error"]
        )
        if write_header:
            writer.writeheader()
        
        # submitting one task per PDF to a process pool
        futures = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for pdf_path, rel_path in pdf_files:
                futures.append(
                    ex.submit(process_one, pdf_path, rel_path, str(output_folder))
                )

            done = 0
            for fut in as_completed(futures):
                try:
                    row = fut.result()
                    writer.writerow(row)
                except Exception as e:
                    print(f"Worker error: {e}")
                done += 1
                # printing prgress every 100 docs so taht we can see the progress or things are stilla live
                if done % 100 == 0:
                    print(f"Progress: {done}/{len(pdf_files)}")

    print("Finished. See:", meta_path)