"""Phase 2 - Preprocessing and train/test split.

1. Drop empty messages and normalise labels.
2. Remove duplicate messages BEFORE splitting, so the same text can never be
   in both the training set and the test set (that leak made the original
   project score a fake 100%).
3. Make one stratified 80/20 split with a fixed seed and save it.

TF-IDF is deliberately NOT fitted here. Its vocabulary and IDF weights must
be learned from training data only, so it lives inside the model pipeline in
Phase 3. That also means the saved model can classify raw text directly.

Run from the repository root:

    python Phase_2_Data_Preprocessing/phase2_preprocessing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import train_test_split

import common


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {"raw_rows": len(df)}
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[(df["message"] != "") & df["label"].isin(["ham", "spam"])]
    stats["after_dropping_empty_or_bad_labels"] = len(df)

    # If one text appears with both labels it is ambiguous; drop all copies.
    conflicting = df.groupby("message")["label"].nunique()
    df = df[~df["message"].isin(conflicting[conflicting > 1].index)]
    stats["conflicting_messages_removed"] = int((conflicting > 1).sum())

    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    stats["after_deduplication"] = len(df)
    return df, stats


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        df, test_size=common.TEST_SIZE, stratify=df["label"],
        random_state=common.RANDOM_STATE)
    # Safety check: no message text may appear on both sides.
    overlap = set(train["message"]) & set(test["message"])
    assert not overlap, f"{len(overlap)} messages leaked into both train and test"
    return train.reset_index(drop=True), test.reset_index(drop=True)


def main():
    common.OUTPUTS.mkdir(exist_ok=True)
    df, stats = prepare(pd.read_csv(common.RAW_DATA))
    train, test = split(df)
    train.to_csv(common.TRAIN_CSV, index=False)
    test.to_csv(common.TEST_CSV, index=False)

    for k, v in stats.items():
        print(f"{k:>38}: {v}")
    for name, part in [("train", train), ("test", test)]:
        c = part["label"].value_counts()
        print(f"{name:>38}: {len(part)} messages "
              f"({c['ham']} ham, {c['spam']} spam, {c['spam'] / len(part):.1%} spam)")

    # Spam messages with digits show the difference between the two cleaners best.
    has_digits = df["message"].str.contains(r"\d")
    sample = df[(df["label"] == "spam") & has_digits].sample(3, random_state=1)["message"]
    print("\nCleaning examples (the choice between them is made in Phase 3):")
    for m in sample:
        print(f"  raw        : {m[:90]}")
        print(f"  basic      : {common.clean_basic(m)[:90]}")
        print(f"  normalized : {common.clean_normalized(m)[:90]}\n")
    print("Phase 2 complete -> outputs/train.csv, outputs/test.csv")


if __name__ == "__main__":
    main()
