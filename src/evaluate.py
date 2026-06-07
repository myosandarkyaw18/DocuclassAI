
"""
Testing Evaluation Script for DocuClassAI
- Loading the trained weighted model
- Running inference on test.csv
- Reporting accuracy, per-class precision/recall/F1
- Saveing results to outputs/evaluation_results.txt
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
import sys
# ----------------------------
# Config
# ----------------------------
BASE        = Path("/Users/myosandarkyaw/DocuClassAI")
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "outputs" / "weighted"
SPLITS      = BASE / "extracted_texts" / "splits"
TEST_CSV    = SPLITS / "test.csv"
RESULTS_DIR = BASE / "outputs"
MAX_LENGTH  = 256


# ----------------------------
# Helpers
# ----------------------------
def _safe_read_text(p: Path) -> str:
    """Reading a text file, returning '' on error so a single bad file doesn't crash eval."""
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def load_test_split(csv_path: Path) -> pd.DataFrame:
    """Reading test.csv, attach the actual document text from disk, drop empties."""
    df = pd.read_csv(csv_path)
    print(f"Test CSV rows: {len(df)}")
    df["__path"] = df["cleaned_text_path"].astype(str).apply(lambda s: Path(s.strip()))
    df["text"]   = df["__path"].apply(_safe_read_text)
    before = len(df)
    df = df[df["text"].str.len() > 0].copy()
    print(f"Test rows after filtering empty: {len(df)}/{before}")
    return df[["text", "canonical_label"]].reset_index(drop=True)


def compute_metrics_detailed(preds, labels, id2label):
    """Building a full per-class precision/recall/F1 report plus macro averages."""
    num_labels = len(id2label)
    tp = np.zeros(num_labels)
    fp = np.zeros(num_labels)
    fn = np.zeros(num_labels)
    # Walking every (prediction, label) pair once 
    for p, l in zip(preds, labels):
        if p == l:
            tp[l] += 1
        else:
            fp[p] += 1
            fn[l] += 1
    
    # Per-class metrics, guarded against divide-by-zero
    precision = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
    recall    = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
    f1        = np.where((precision + recall) > 0,
                         2 * precision * recall / (precision + recall), 0.0)

    accuracy  = (np.array(preds) == np.array(labels)).mean()
    macro_f1  = f1.mean()
    macro_p   = precision.mean()
    macro_r   = recall.mean()
    # Packing the per-class breakdown into a dict for easy reporting / saving
    return {
        "accuracy":        accuracy,
        "macro_f1":        macro_f1,
        "macro_precision": macro_p,
        "macro_recall":    macro_r,
        "per_class": {
            id2label[i]: {
                "precision": round(precision[i], 4),
                "recall":    round(recall[i], 4),
                "f1":        round(f1[i], 4),
                "support":   int(tp[i] + fn[i]),
            }
            for i in range(num_labels)
        }
    }


# ----------------------------
# Main
# ----------------------------
def main():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_DIR}.")
    # Load tokenizer + model from the saved checkpoint
    print(f"Loading model from: {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=True)
    model     = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()
    # The label maps were saved with the model when training finished
    id2label   = model.config.id2label
    label2id   = model.config.label2id
    num_labels = len(id2label)
    print(f"Model loaded. {num_labels} document classes.")
    # Loading and label-encoding the test split
    test_df = load_test_split(TEST_CSV)
    test_df["label"] = test_df["canonical_label"].map(label2id).astype(int)

    ds_test = Dataset.from_pandas(test_df[["text", "label"]], preserve_index=False)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    ds_test       = ds_test.map(tokenize, batched=True, remove_columns=["text"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    # Using a stripped-down TrainingArguments (we're only predicting, not trainin
    import inspect
    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / "eval_tmp"),
        per_device_eval_batch_size=8,
        report_to="none",
    )
    # Building the Trainer kwargs in a way that works with both old and new HF versions
    trainer_kwargs = dict(
        model=model,
        args=args,
        data_collator=data_collator,
    )
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print("\nRunning inference on test set...")
    predictions = trainer.predict(ds_test)
    logits = predictions.predictions
    preds  = np.argmax(logits, axis=-1).tolist()
    labels = predictions.label_ids.tolist()
    # Computing the full metric report
    results = compute_metrics_detailed(preds, labels, id2label)

    print("\n" + "="*60)
    print("FINAL TEST RESULTS")
    print("="*60)
    print(f"Accuracy:        {results['accuracy']*100:.2f}%")
    print(f"Macro F1:        {results['macro_f1']*100:.2f}%")
    print(f"Macro Precision: {results['macro_precision']*100:.2f}%")
    print(f"Macro Recall:    {results['macro_recall']*100:.2f}%")
    print()
    print(f"{'Document Type':<45} {'P':>6} {'R':>6} {'F1':>6} {'N':>6}")
    print("-"*72)
    for label, m in sorted(results["per_class"].items()):
        print(f"{label:<45} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>6}")
   # Persisting the same report to a text file for sharing / inclusion in reports
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "evaluation_results.txt"
    with open(out_path, "w") as f:
        f.write("DocuClassAI — DistilBERT Test Evaluation (26 Classes)\n")
        f.write("="*60 + "\n")
        f.write(f"Model:           {MODEL_DIR}\n")
        f.write(f"Test samples:    {len(test_df)}\n")
        f.write(f"Num labels:      {num_labels}\n\n")
        f.write(f"Accuracy:        {results['accuracy']*100:.2f}%\n")
        f.write(f"Macro F1:        {results['macro_f1']*100:.2f}%\n")
        f.write(f"Macro Precision: {results['macro_precision']*100:.2f}%\n")
        f.write(f"Macro Recall:    {results['macro_recall']*100:.2f}%\n\n")
        f.write(f"{'Document Type':<45} {'P':>6} {'R':>6} {'F1':>6} {'N':>6}\n")
        f.write("-"*72 + "\n")
        for label, m in sorted(results["per_class"].items()):
            f.write(f"{label:<45} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>6}\n")

    print(f"\nResults saved to: {out_path}")

    pred_labels = [id2label[p] for p in preds]
    true_labels = [id2label[l] for l in labels]
    pred_df = pd.DataFrame({
        "true_label": true_labels,
        "pred_label": pred_labels,
        "correct":    [p == t for p, t in zip(pred_labels, true_labels)]
    })
    pred_csv = RESULTS_DIR / "test_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"Predictions saved to: {pred_csv}")


if __name__ == "__main__":
    main()