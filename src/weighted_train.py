
"""
DocuClassAI - Training with Weighted Loss to fix class imbalance
"""

from __future__ import annotations

import os
import inspect
from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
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
#all the hyperparameters are gathered here so they are easy to look
SEED = 42
MODEL_NAME = os.environ.get("BASELINE_MODEL", "distilbert-base-uncased")
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "256"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/weighted")

# Locations of the train/val CSVs produced by documents csv.py
BASE = Path(__file__).resolve().parent.parent
SPLITS = BASE / "extracted_texts" / "splits"
TRAIN_CSV = SPLITS / "train.csv"
VAL_CSV   = SPLITS / "val.csv"


# ----------------------------
# Weighted Trainer
# ----------------------------
class WeightedTrainer(Trainer):
    """Customizing Trainer that applies class weights to the loss function."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights  # torch.Tensor of shape [num_labels]

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # popping labels out so we can compute the loss ourselves
        labels = inputs.pop("labels")
        
        # forwarding pass through the mdoel - no losscomputed we removed labels
        outputs = model(**inputs)
        logits = outputs.logits

        # Weighted cross entropy
        loss_fn = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


# ----------------------------
# Helpers
# ----------------------------
def _safe_read_text(p: Path) -> str:
    # reading a text file returning if anything goes wrong instead of crashing
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def resolve_path(path_str: str, base: Path) -> Path:
    # allowing CSVs to use wither absolute paths or paths relative to base 
    s = (path_str or "").strip()
    p = Path(s)
    if p.is_absolute():
        return p
    return base / p


def load_split(csv_path: Path, base: Path, name: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"[{name}] CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"\n[{name}] Loaded CSV rows: {len(df)}")
    # resolving text paths relative to the project base then read each file
    df["__resolved_path"] = df["cleaned_text_path"].astype(str).apply(
        lambda s: resolve_path(s, base)
    )
    df["text"] = df["__resolved_path"].apply(_safe_read_text)
    # droppinga any docs where the text file was empty or unreachable
    df = df[df["text"].str.len() > 0].copy()
    print(f"[{name}] Rows after filtering empty: {len(df)}")
    # returns only the columns the model needs
    return df[["text", "canonical_label"]].reset_index(drop=True)


def build_label_maps(train_df, val_df):
    """Building label2id / id2label dicts from the union of train+val labels (sorted for determinism)."""
    labels = sorted(
        set(train_df["canonical_label"].unique()) |
        set(val_df["canonical_label"].unique())
    )
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label  = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


def compute_class_weights(train_df, label2id):
    """
    Computing inverse-frequency weights for each class.
    Classes with fewer samples get higher weights.
    """
    num_labels = len(label2id)
    counts = np.zeros(num_labels)
    for lab, idx in label2id.items():
        counts[idx] = (train_df["canonical_label"] == lab).sum()

    # Avoiding division by zero
    counts = np.where(counts == 0, 1, counts)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_labels  # normalise
    return torch.tensor(weights, dtype=torch.float)


def compute_metrics(eval_pred):
    """Computing accuracy and macro-F1 on the validation set without sklearn."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean().item() if len(labels) else 0.0

    # Macro F1 without sklearn
    # Computing per-class true positives or false positives or false negatives,
    # then derive precision, recall, F1 per class and average.
    num_labels = logits.shape[1]
    tp = np.zeros(num_labels)
    fp = np.zeros(num_labels)
    fn = np.zeros(num_labels)
    for p, l in zip(preds, labels):
        if p == l:
            tp[l] += 1
        else:
            fp[p] += 1
            fn[l] += 1
    precision = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
    recall    = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
    f1        = np.where((precision + recall) > 0,
                         2 * precision * recall / (precision + recall), 0.0)
    return {"accuracy": acc, "macro_f1": f1.mean()}


# ----------------------------
# Main
# ----------------------------
def main():
    # setting every relevant random seed so runs are reproducible
    set_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # loading and preparing the training and validation split
    train_df = load_split(TRAIN_CSV, BASE, "TRAIN")
    val_df   = load_split(VAL_CSV,   BASE, "VAL")

    print(f"\nFinal TRAIN rows: {len(train_df)}")
    print(f"Final VAL rows:   {len(val_df)}")

    # building the label <-> id mappings and report number of classes
    label2id, id2label = build_label_maps(train_df, val_df)
    print(f"Num labels: {len(label2id)}")

    # Computing class weights
    class_weights = compute_class_weights(train_df, label2id)
    print("\nClass weights (higher = more attention to that class):")
    for lab, idx in sorted(label2id.items()):
        print(f"  {lab:<45} {class_weights[idx]:.4f}")

    # Encoding labels
    train_df["label"] = train_df["canonical_label"].map(label2id).astype(int)
    val_df["label"]   = val_df["canonical_label"].map(label2id).astype(int)

    ds_train = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    ds_val   = Dataset.from_pandas(val_df[["text", "label"]],   preserve_index=False)
    dsd = DatasetDict(train=ds_train, validation=ds_val)
    # Loading the tokenizer matching the chosen backbone
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    def tokenize(batch):
        # Truncate long docs to MAX_LENGTH tokens. Padding is handled by the data collator.
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)
    # Tokenise everything up front; remove the raw "text" column to save memory
    dsd = dsd.map(tokenize, batched=True, remove_columns=["text"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Loading the pretrained backbone with a fresh classification head sized for our labels.
    # ignore_mismatched_sizes=True lets us replace any pre-existing classifier head.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    # all training hyperparameters are here
    args = TrainingArguments(
        output_dir=str(BASE / OUTPUT_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        seed=SEED,
    )

    # Building trainer kwargs (compatible with old and new transformers)
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=dsd["train"],
        eval_dataset=dsd["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = WeightedTrainer(**trainer_kwargs)

    print("\nStarting training with weighted loss...")
    trainer.train()

    print("\nFinal eval:")
    metrics = trainer.evaluate()
    print(metrics)

    trainer.save_model(str(BASE / OUTPUT_DIR))
    tokenizer.save_pretrained(str(BASE / OUTPUT_DIR))
    print(f"\nSaved model to: {BASE / OUTPUT_DIR}")


if __name__ == "__main__":
    main()