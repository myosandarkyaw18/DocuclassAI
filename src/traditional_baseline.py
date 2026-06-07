#!/usr/bin/env python3
"""
DocuClassAI - Traditional ML Baseline
TF-IDF + Logistic Regression / SVM / Random Forest
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import time

BASE = Path(__file__).resolve().parent.parent
SPLITS = BASE / "extracted_texts" / "splits"

# ── Load data ─────────────────────────────────────────────────────
def load_split(csv_path, name):
    df = pd.read_csv(csv_path)
    print(f"[{name}] Loaded: {len(df)} rows")
    texts, labels = [], []
    for _, row in df.iterrows():
        try:
            text = Path(row["cleaned_text_path"]).read_text(
                encoding="utf-8", errors="ignore").strip()
            if text:
                texts.append(text)
                labels.append(row["canonical_label"])
        except:
            pass
    print(f"[{name}] Non-empty: {len(texts)}")
    return texts, labels

print("Loading data...")
train_texts, train_labels = load_split(SPLITS / "train.csv", "TRAIN")
test_texts,  test_labels  = load_split(SPLITS / "test.csv",  "TEST")

# ── TF-IDF vectorisation ──────────────────────────────────────────
print("\nVectorising with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2
)
X_train = vectorizer.fit_transform(train_texts)
X_test  = vectorizer.transform(test_texts)
print(f"Feature matrix: {X_train.shape}")

# ── Models ────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, class_weight="balanced"
    ),
    "Linear SVM": LinearSVC(
        max_iter=2000, C=1.0, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),
}

# ── Train and evaluate ────────────────────────────────────────────
results = []
for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"Training {name}...")
    print(f"{'='*50}")
    
    start = time.time()
    model.fit(X_train, train_labels)
    elapsed = time.time() - start

    preds = model.predict(X_test)
    acc      = accuracy_score(test_labels, preds)
    macro_f1 = f1_score(test_labels, preds,
                        average="macro", zero_division=0)
    macro_p  = f1_score(test_labels, preds,
                        average="macro", zero_division=0)
    macro_r  = f1_score(test_labels, preds,
                        average="macro", zero_division=0)

    print(f"Training time: {elapsed:.1f}s")
    print(f"Accuracy:      {acc*100:.2f}%")
    print(f"Macro F1:      {macro_f1*100:.2f}%")
    print(f"\nPer-class report:")
    print(classification_report(test_labels, preds, zero_division=0))

    results.append({
        "model":    name,
        "accuracy": f"{acc*100:.2f}%",
        "macro_f1": f"{macro_f1*100:.2f}%",
        "time":     f"{elapsed:.1f}s"
    })

# ── Save results ──────────────────────────────────────────────────
out = BASE / "outputs" / "traditional_ml_results.txt"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    f.write("DocuClassAI — Traditional ML Baseline Results\n")
    f.write("="*50 + "\n\n")
    for r in results:
        f.write(f"Model: {r['model']}\n")
        f.write(f"Accuracy: {r['accuracy']}\n")
        f.write(f"Macro F1: {r['macro_f1']}\n")
        f.write(f"Training time: {r['time']}\n")
        f.write("-"*50 + "\n")
print(f"\nSaved to: {out}")