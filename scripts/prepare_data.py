"""Build one clean CSV from the OPP-115 data.

Input (see data/README.md):
  data/raw/Polisis_Benchmark/raw_data/*.csv        -> one file per policy, gives the policy name
  data/raw/Polisis_Benchmark/datasets/Majority/*  -> majority vote labels per paragraph

Output:
  data/processed/opp115_majority.csv
  columns: policy, segment_id, text, clean_text, <12 category columns with 0/1>

Why majority labels? Each OPP-115 policy was labelled by 3 law students.
"Majority" keeps a label only if most annotators agreed, which is less noisy
than taking every label any annotator gave ("union").
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, PROCESSED_CSV, RAW_DIR  # noqa: E402
from src.preprocess import clean_text  # noqa: E402


def key(text: str) -> str:
    """Matching key: letters and digits only, so small spacing differences don't matter."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def main() -> None:
    # 1. Paragraphs with their policy name
    frames = []
    for f in sorted((RAW_DIR / "raw_data").glob("*.csv")):
        df = pd.read_csv(f, header=None, names=["segment_id", "text", "label"])
        df["policy"] = f.stem
        frames.append(df)
    raw = pd.concat(frames)
    segments = raw.drop_duplicates(["policy", "segment_id"])[["policy", "segment_id", "text"]]
    segments["key"] = segments["text"].map(key)
    segments = segments.drop_duplicates("key")

    # 2. Majority vote labels (one row per paragraph-label pair)
    maj = pd.concat(
        pd.read_csv(RAW_DIR / "datasets" / "Majority" / f"{s}_dataset.csv", header=None, names=["text", "label"])
        for s in ["train", "validation", "test"]
    )
    maj["key"] = maj["text"].map(key)
    maj = maj.merge(segments[["key", "policy", "segment_id"]], on="key", how="inner")

    # 3. One row per paragraph, one 0/1 column per category (multi label)
    wide = pd.crosstab([maj["policy"], maj["segment_id"]], maj["label"]).clip(upper=1)
    wide = wide.reindex(columns=CATEGORIES, fill_value=0).reset_index()
    wide = wide.merge(segments[["policy", "segment_id", "text"]], on=["policy", "segment_id"])
    wide["text"] = wide["text"].str.strip()
    wide["clean_text"] = wide["text"].map(clean_text)
    wide = wide[wide["clean_text"].str.len() > 0]

    cols = ["policy", "segment_id", "text", "clean_text"] + CATEGORIES
    wide = wide[cols].sort_values(["policy", "segment_id"])
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(PROCESSED_CSV, index=False)

    print(f"Saved {len(wide)} paragraphs from {wide['policy'].nunique()} policies -> {PROCESSED_CSV}")
    print(f"Average labels per paragraph: {wide[CATEGORIES].sum(axis=1).mean():.2f}")
    print(wide[CATEGORIES].sum().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
