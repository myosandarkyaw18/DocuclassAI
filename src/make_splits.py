import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE = Path("/Users/myosandarkyaw/DocuClassAI")
docs_path = BASE / "extracted_texts" / "documents.csv"

df = pd.read_csv(docs_path)

# Basic sanity check
required_cols = {"doc_id", "cleaned_text_path", "canonical_label"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"documents.csv missing columns: {missing}")

# First split: train (80%) vs temp (20%)
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["canonical_label"]
)

# Second split: val (10%) vs test (10%) from temp (20%)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["canonical_label"]
)

out_dir = BASE / "extracted_texts" / "splits"
out_dir.mkdir(parents=True, exist_ok=True)

train_path = out_dir / "train.csv"
val_path = out_dir / "val.csv"
test_path = out_dir / "test.csv"

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print("✅ Saved splits to:", out_dir)
print("Train:", len(train_df))
print("Val:  ", len(val_df))
print("Test: ", len(test_df))

# Optional: show per-class counts to verify stratification
print("\nTrain label counts (top 10):")
print(train_df["canonical_label"].value_counts().head(10))
print("\nVal label counts (top 10):")
print(val_df["canonical_label"].value_counts().head(10))
print("\nTest label counts (top 10):")
print(test_df["canonical_label"].value_counts().head(10))