# This file downloads the dataset and cleans it.
# train.py and the notebooks use these functions, so the cleaning is the same everywhere.

import os
import pandas as pd
from pathlib import Path

# Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# Texts shorter than this are removed (the app uses the same limit)
MIN_CHARS = 20


def download_data():
    # Only download if we don't already have the files
    if os.path.exists(RAW_DIR / "train.csv") and os.path.exists(RAW_DIR / "test.csv"):
        return

    from datasets import load_dataset

    print("Downloading dataset from Hugging Face...")
    dataset = load_dataset("inokusan/human_ai_text_classification")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset["train"].to_pandas().to_csv(RAW_DIR / "train.csv", index=False)
    dataset["test"].to_pandas().to_csv(RAW_DIR / "test.csv", index=False)
    print("Dataset saved!")


def load_raw_data():
    download_data()
    train_df = pd.read_csv(RAW_DIR / "train.csv")
    test_df = pd.read_csv(RAW_DIR / "test.csv")
    return train_df, test_df


def clean_data(df):
    # Remove empty rows
    df = df.dropna()

    # Remove spaces at the start and end of each text
    df["text"] = df["text"].astype(str).str.strip()

    # Remove very short texts
    df = df[df["text"].str.len() >= MIN_CHARS]

    # Remove duplicate texts
    df = df.drop_duplicates(subset="text")

    return df


def load_clean_data():
    train_df, test_df = load_raw_data()

    train_df = clean_data(train_df)
    test_df = clean_data(test_df)

    # Remove any test text that is also in the training data
    test_df = test_df[~test_df["text"].isin(train_df["text"])]

    # Save the cleaned data
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train_clean.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_clean.csv", index=False)

    return train_df, test_df


# Run this file directly to check the data
if __name__ == "__main__":
    train_df, test_df = load_clean_data()
    print("Clean training data:", train_df.shape)
    print("Clean testing data:", test_df.shape)
