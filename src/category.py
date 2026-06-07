""" Per category statistics report 
After test has run, this code reads the extraction metadata CSV and produces a summary per document category """

import pandas as pd

from pathlib import Path
BASE = Path(__file__).resolve().parent.parent
meta_path = BASE / "extracted_texts" / "extraction_metadata.csv"
out_path = BASE / "extracted_texts" / "category_summary.csv"
#  loading the data into a Dataframe
df = pd.read_csv(meta_path)

print("Total documents:", len(df))
print("Columns:", df.columns.tolist())

# Keep only successful extractions (filtering)
df_ok = df[df["status"] == "ok"].copy()

# computing words if missing
if "words" not in df_ok.columns:
    df_ok["words"] = pd.to_numeric(df_ok["chars"], errors="coerce") / 5

# Grouping by category folder name and compute aggregate statistics
summary = (
    df_ok
    .groupby("category")
    .agg(
        num_docs=("rel_path", "count"),
        avg_words=("words", "mean"),
        median_words=("words", "median"),
        ocr_rate=("used_ocr", "mean")
    )
    .reset_index()
)
# Converting the OCR rate to a percentage and round numbers for readability
summary["ocr_rate"] = (summary["ocr_rate"] * 100).round(1)
summary["avg_words"] = summary["avg_words"].round(0)
summary["median_words"] = summary["median_words"].round(0)

print(summary)

# Save output
out_path = "/Users/myosandarkyaw/DocuClassAI/extracted_texts/category_summary.csv"
summary.to_csv(out_path, index=False)

print(" Saved summary to:", out_path)
