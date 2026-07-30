"""Chronological train/val/test splitter."""
import pandas as pd
import os


def save_splits(train_df, val_df, test_df):

    os.makedirs("data/splits", exist_ok=True)

    train_df.to_csv(
        "data/splits/train.csv",
        index=False
    )

    val_df.to_csv(
        "data/splits/validation.csv",
        index=False
    )

    test_df.to_csv(
        "data/splits/test.csv",
        index=False
    )

    print("Dataset splits saved successfully!")

def split_dataset(df):
    """
    Split dataset chronologically according to the paper.

    Train      : 1901-1999
    Validation : 2000-2011
    Test       : 2012-2024
    """

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    train_df = df[df["Date"].dt.year <= 1999]

    val_df = df[
        (df["Date"].dt.year >= 2000)
        &
        (df["Date"].dt.year <= 2011)
    ]

    test_df = df[df["Date"].dt.year >= 2012]

    return train_df, val_df, test_df