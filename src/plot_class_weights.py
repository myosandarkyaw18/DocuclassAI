#!/usr/bin/env python3
"""
DocuClassAI - Plot Class Weights
Computes and visualises inverse-frequency class weights from training data.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("/Users/myosandarkyaw/DocuClassAI")

# ── Load training data and compute weights ──────────────────────────
train_df = pd.read_csv(BASE / "extracted_texts" / "splits" / "train.csv")

label_counts = train_df["canonical_label"].value_counts()
labels_sorted = sorted(label_counts.index)
num_labels = len(labels_sorted)

counts = np.array([label_counts[l] for l in labels_sorted], dtype=float)
counts = np.where(counts == 0, 1, counts)
weights = 1.0 / counts
weights = weights / weights.sum() * num_labels

# Sort by weight descending for better visualisation
sorted_idx = np.argsort(weights)[::-1]
labels_plot = [labels_sorted[i] for i in sorted_idx]
weights_plot = weights[sorted_idx]

print("Computed weights:")
for l, w in zip(labels_plot, weights_plot):
    print(f"  {l:<45} {w:.4f}")

# ── Colors ───────────────────────────────────────────────────────────
colors = []
for l, w in zip(labels_plot, weights_plot):
    if l == "CIL":
        colors.append("#C0392B")       # red — dominant class
    elif w > 1.5:
        colors.append("#0D7C6E")       # dark teal — very high weight
    elif w > 0.8:
        colors.append("#1D9E75")       # teal
    elif w > 0.4:
        colors.append("#5DCAA5")       # mid teal
    else:
        colors.append("#9FE1CB")       # light teal — low weight

# ── Plot ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 10))

bars = ax.barh(labels_plot, weights_plot, color=colors,
               edgecolor="white", linewidth=0.5)

for bar, w in zip(bars, weights_plot):
    ax.text(w + 0.03, bar.get_y() + bar.get_height() / 2,
            f"{w:.4f}", va="center", fontsize=8, color="#333333")

ax.axvline(x=1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax.text(1.02, len(labels_plot) - 0.5, "balanced = 1.0",
        fontsize=8, color="gray", va="center")

ax.set_xlabel("Inverse-frequency weight", fontsize=12)
ax.set_title(
    f"Class Weights — DistilBERT Weighted Training ({num_labels} classes)\n"
    f"CIL ({weights_plot[-1]:.4f}) vs Coal Mining ({weights_plot[0]:.4f}) "
    f"= {weights_plot[0]/weights_plot[-1]:.0f}× ratio",
    fontsize=13
)

ax.invert_yaxis()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()

# ── Save ─────────────────────────────────────────────────────────────
out = BASE / "outputs" / "class_weights.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nSaved to: {out}")