
"""
Baseline training script - compatible with latest transformers
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ----------------------------
# Config
# ----------------------------
SEED = 42
MODEL_NAME = os.environ.get("BASELINE_MODEL", "distilbert-base-uncased")
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "256"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/weighted")

BASE = Path(__file__).resolve().parent.parent
SPLITS = BASE / "extracted_texts" / "splits"
TRAIN_CSV = SPLITS / "train.csv"
VAL_CSV   = SPLITS / "val.csv"


# ----------------------------
# Helpers
# ----------------------------
def _safe_read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def resolve_path(path_str: str, base: Path) -> Path:
    s = (path_str or "").strip()
    p = Path(s)
    if p.is_absolute():
        return p
    return base / p


def load_split(csv_path: Path, base: Path, name: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"[{name}] CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"\n[{name}] Loaded CSV rows: {len(df)} from {csv_path}")

    df["__resolved_path"] = df["cleaned_text_path"].astype(str).apply(lambda s: resolve_path(s, base))
    df["__exists"] = df["__resolved_path"].apply(lambda p: p.exists())
    print(f"[{name}] Text file exists rate: {df['__exists'].mean():.3f} ({df['__exists'].sum()}/{len(df)})")

    df["text"] = df["__resolved_path"].apply(_safe_read_text)
    nonempty = (df["text"].str.len() > 0).sum()
    print(f"[{name}] Non-empty texts: {nonempty}/{len(df)}")

    if nonempty == 0:
        for p in df["__resolved_path"].head(5).tolist():
            print("  ", p, "exists=", p.exists())
        raise RuntimeError(f"[{name}] All texts are empty.")

    df = df[df["text"].str.len() > 0].copy()
    print(f"[{name}] Rows kept after filtering empty text: {len(df)}")
    return df[["text", "canonical_label"]].reset_index(drop=True)


def build_label_maps(train_df, val_df):
    labels = sorted(set(train_df["canonical_label"].unique()) | set(val_df["canonical_label"].unique()))
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label  = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean().item() if len(labels) else 0.0
    return {"accuracy": acc}


# ----------------------------
# Main
# ----------------------------
def main():
    set_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_df = load_split(TRAIN_CSV, BASE, "TRAIN")
    val_df   = load_split(VAL_CSV,   BASE, "VAL")

    print(f"\nFinal TRAIN rows: {len(train_df)}")
    print(f"Final VAL rows:   {len(val_df)}")

    label2id, id2label = build_label_maps(train_df, val_df)
    print(f"Num labels: {len(label2id)}")

    train_df["label"] = train_df["canonical_label"].map(label2id).astype(int)
    val_df["label"]   = val_df["canonical_label"].map(label2id).astype(int)

    ds_train = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    ds_val   = Dataset.from_pandas(val_df[["text", "label"]],   preserve_index=False)
    dsd = DatasetDict(train=ds_train, validation=ds_val)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    dsd = dsd.map(tokenize, batched=True, remove_columns=["text"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to="none",
        seed=SEED,
    )

    # Compatible with both old and new transformers versions
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=dsd["train"],
        eval_dataset=dsd["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    import inspect
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print("\nStarting training...")
    trainer.train()

    print("\nFinal eval:")
    metrics = trainer.evaluate()
    print(metrics)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nSaved model to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()