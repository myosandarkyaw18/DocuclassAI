#!/usr/bin/env python3
"""
DocuClassAI - Confusion Matrix
Generates confusion matrix from test_predictions.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix

BASE = Path("/Users/myosandarkyaw/DocuClassAI")

# Load predictions
df = pd.read_csv(BASE / "outputs" / "test_predictions.csv")

labels = sorted(df["true_label"].unique())

# Shorten label names for readability
short_labels = {
    "AFFORDABLE_HOUSING_STATEMENT": "Affordable Housing",
    "AIR_QUALITY_ASSESSMENT": "Air Quality",
    "BIODIVERSITY_SURVEY_REPORT": "Biodiversity",
    "CIL": "CIL",
    "COAL_MINING_RISK_ASSESSMENT": "Coal Mining",
    "DAYLIGHT_SUNLIGHT_ASSESSMENT": "Daylight/Sunlight",
    "DESIGN_ACCESS_STATEMENT": "Design & Access",
    "ENVIRONMENTAL_STATEMENT": "Environmental Stmt",
    "FIRE_STATEMENT": "Fire Statement",
    "FLOOD_RISK_ASSESSMENT": "Flood Risk",
    "FOUL_SEWAGE": "Foul Sewage",
    "HERITAGE_STATEMENT": "Heritage",
    "LANDSCAPING_DETAILS": "Landscaping",
    "LAND_CONTAMINATION_ASSESSMENT": "Land Contamination",
    "LIGHTING_ASSESSMENT": "Lighting",
    "NOISE_IMPACT_ASSESSMENT": "Noise Impact",
    "PLANNING_STATEMENT": "Planning Stmt",
    "SITE_WASTE_MANAGEMENT_PLAN": "Site Waste",
    "STATEMENT_OF_COMMUNITY_INVOLVEMENT": "Community Involvement",
    "STRUCTURAL_SURVEY": "Structural Survey",
    "SUDS": "SUDS",
    "SUSTAINABILITY_APPRAISAL": "Sustainability",
    "TRANSPORT_ASSESSMENT": "Transport",
    "TRAVEL_PLAN": "Travel Plan",
    "TREE_SURVEY": "Tree Survey",
    "VENT_EXTRACTION_STATEMENT": "Vent/Extraction",
}

short = [short_labels.get(l, l) for l in labels]

# Build confusion matrix
cm = confusion_matrix(df["true_label"], df["pred_label"], labels=labels)

# ── Plot ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(22, 18))

# Normalise by row (true label) for better readability
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
cm_norm = np.nan_to_num(cm_norm)

im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Labels
ax.set_xticks(range(len(short)))
ax.set_yticks(range(len(short)))
ax.set_xticklabels(short, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(short, fontsize=9)

# Add numbers inside cells
thresh = cm_norm.max() / 2.0
for i in range(len(labels)):
    for j in range(len(labels)):
        if cm[i, j] > 0:
            ax.text(j, i, str(cm[i, j]),
                   ha="center", va="center", fontsize=7,
                   color="white" if cm_norm[i, j] > thresh else "black")

ax.set_ylabel("True Label", fontsize=13)
ax.set_xlabel("Predicted Label", fontsize=13)
ax.set_title(
    "DocuClassAI — Confusion Matrix\nDistilBERT Weighted",
    fontsize=14, pad=20
)

plt.tight_layout()

# Save
out = BASE / "outputs" / "confusion_matrix.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved to: {out}")
plt.close()

# ── Print misclassifications ──────────────────────────────────────
print("\nTop misclassifications:")
wrong = df[df["correct"] == False]
misclass = wrong.groupby(["true_label", "pred_label"]).size().reset_index(name="count")
misclass = misclass.sort_values("count", ascending=False)
print(misclass.head(15).to_string(index=False))