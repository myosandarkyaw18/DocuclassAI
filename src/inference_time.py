#!/usr/bin/env python3
"""
DocuClassAI - Inference Timing and Memory Test
"""

import time
import os
import psutil
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

BASE = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE / "outputs" / "weighted"
TEST_CSV = BASE / "extracted_texts" / "splits" / "test.csv"

# Load model
print("Loading model...")
start = time.time()
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.eval()
load_time = time.time() - start
print(f"Model load time: {load_time:.2f}s")

# Memory usage
process = psutil.Process(os.getpid())
memory_mb = process.memory_info().rss / 1024 / 1024
print(f"Memory usage: {memory_mb:.1f} MB")

# Load test documents
df = pd.read_csv(TEST_CSV)
texts = []
for _, row in df.head(20).iterrows():
    try:
        text = Path(row["cleaned_text_path"]).read_text(
            encoding="utf-8", errors="ignore").strip()
        if text:
            texts.append(text)
    except:
        pass

# Time inference
print(f"\nTiming inference on {len(texts)} documents...")
times = []
for text in texts:
    start = time.time()
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model(**inputs)
    elapsed = time.time() - start
    times.append(elapsed)

import numpy as np
print(f"\nInference timing results:")
print(f"Average: {np.mean(times):.3f}s")
print(f"Min:     {np.min(times):.3f}s")
print(f"Max:     {np.max(times):.3f}s")
print(f"Median:  {np.median(times):.3f}s")
print(f"\nMemory after inference: {process.memory_info().rss/1024/1024:.1f} MB")