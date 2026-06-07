"""
canonicalize_metadata.py

Maps the messy raw folder names into a clean, fixed set of class labels
(the "canonical" labels) that the model will actually be trained on.
 """

import pandas as pd
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
meta_path = BASE / "extracted_texts" / "extraction_metadata.csv"
tax_path  = BASE / "data" / "taxonomy_v1.json"
map_path  = BASE / "data" / "label_mapping.csv"   # ✅ NEW
# laoding the metadta csv and json taxonomy
df = pd.read_csv(meta_path)
taxonomy = json.loads(tax_path.read_text(encoding="utf-8"))

# 1) Strip leading "Train-v0/" if it is  present
df["category"] = df["category"].astype(str).str.replace(r"^Train-v0/", "", regex=True)

# 2) Collapse subfolders: keep only top-level folder
df["raw_label"] = df["category"].str.split("/").str[0]

# 3) Special case: merge all fire statements into one raw label
df.loc[df["raw_label"].str.contains("Fire Statements", case=False, na=False), "raw_label"] = "Fire Statements"

# -------------------------
#  Use explicit label mapping if available
# -------------------------
if map_path.exists():
    mapping = pd.read_csv(map_path)

    # sanity check columns
    if not {"raw_label", "canonical_label"}.issubset(mapping.columns):
        raise ValueError("label_mapping.csv must contain columns: raw_label, canonical_label")

    # merging adds mapping.canonical_label as a column
    df = df.merge(mapping, on="raw_label", how="left", suffixes=("", "_mapped"))
else:
    df["canonical_label"] = pd.NA

# -------------------------
# Fallback: if still missing, try taxonomy display-name matching
# -------------------------
display_to_key = {v.lower(): k for k, v in taxonomy.items()}

def fallback_to_taxonomy(raw_label: str) -> str:
    """Trying a case-insensitive lookup in the taxonomy; otherwise mark as OTHER."""
    key = display_to_key.get(str(raw_label).strip().lower())
    return key if key else "OTHER"

# If mapping didn't fill it, fill using fallback
df["canonical_label"] = df["canonical_label"].fillna(df["raw_label"].apply(fallback_to_taxonomy))

# Save output
out_path = BASE / "extracted_texts" / "extraction_metadata_canonical.csv"
df.to_csv(out_path, index=False)

print("Saved:", out_path)
print(df["canonical_label"].value_counts().head(30))

print("\nTop unmapped raw labels:")
print(df[df["canonical_label"] == "OTHER"]["raw_label"].value_counts().head(50))
