
"""
DocuClassAI - Make Splits (Fixed Version)

- Reading from extraction_metadata_canonical.csv instead of documents.csv
- Verifying each cleaned text file actually exists and has content
- Handling path building correctly for Train-v0 structure
- Using stratified split to maintain class distribution
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE = Path("/Users/myosandarkyaw/DocuClassAI")
META = BASE / "extracted_texts" / "extraction_metadata_canonical.csv"
OUT_DIR = BASE / "extracted_texts" / "splits"


def build_cleaned_path(rel_path: str) -> str:
    """Building the cleaned text file path from a relative PDF path."""
    p = Path(rel_path.replace("Train-v0/", ""))
    return str(BASE / "extracted_texts" / "Train-v0" / p.parent / (p.stem + "_cleaned.txt"))


def main():
    # Loading  metadata produced by canonicalize_metadata.py
    meta = pd.read_csv(META)
    print(f"Total documents in metadata: {len(meta)}")

    # Only keeping successfully extracted documents
    ok = meta[meta["status"] == "ok"].copy()
    print(f"Successfully extracted: {len(ok)}")

    # Building cleaned text paths to each cleaned text file
    ok["cleaned_text_path"] = ok["rel_path"].apply(build_cleaned_path)
    ok["doc_id"] = ok["rel_path"]

    # Verify files exist and have content
    ok["exists"] = ok["cleaned_text_path"].apply(
        lambda p: Path(p).exists() and Path(p).stat().st_size > 50
    )
    valid = ok[ok["exists"]].copy()
    missing = ok[~ok["exists"]]

    print(f"Valid text files: {len(valid)}")
    print(f"Missing text files: {len(missing)}")
    # if misssing, print which classes are mostly affected
    if len(missing) > 0:
        print("\nMissing files by label:")
        print(missing["canonical_label"].value_counts())

    # Keeping only needed columns
    df = valid[["doc_id", "cleaned_text_path", "canonical_label"]].reset_index(drop=True)

    print(f"\nLabel distribution:")
    print(df["canonical_label"].value_counts())

    # Checking minimum samples per class for stratification
    min_samples = df["canonical_label"].value_counts().min()
    print(f"\nMinimum samples per class: {min_samples}")

    # Stratified split: train (80%) vs temp (20%)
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

    # Saving splits
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR   / "val.csv",   index=False)
    test_df.to_csv(OUT_DIR  / "test.csv",  index=False)

    print(f"\nSaved splits to: {OUT_DIR}")
    print(f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    print(f"Total: {len(train_df)+len(val_df)+len(test_df)}")

    # Showing per-class counts
    print("\nTrain label counts:")
    print(train_df["canonical_label"].value_counts())
    print("\nVal label counts:")
    print(val_df["canonical_label"].value_counts())
    print("\nTest label counts:")
    print(test_df["canonical_label"].value_counts())


if __name__ == "__main__":
    main()