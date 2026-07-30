import os
import pandas as pd

from src.core.features2 import (
    create_features_01mm,
    RAIN_THRESHOLD
)


RAW_DATA_PATH = "data/raw/data.csv"
FEATURE_OUTPUT_PATH = "data/features/rainfall_features_01mm.csv"
SPLIT_OUTPUT_DIRECTORY = "data/splits_01mm"


def save_splits(train_df, val_df, test_df):
    os.makedirs(
        SPLIT_OUTPUT_DIRECTORY,
        exist_ok=True
    )

    train_df.to_csv(
        os.path.join(
            SPLIT_OUTPUT_DIRECTORY,
            "train.csv"
        ),
        index=False
    )

    val_df.to_csv(
        os.path.join(
            SPLIT_OUTPUT_DIRECTORY,
            "validation.csv"
        ),
        index=False
    )

    test_df.to_csv(
        os.path.join(
            SPLIT_OUTPUT_DIRECTORY,
            "test.csv"
        ),
        index=False
    )


def print_distribution(df, name):
    print(f"\n{name} class counts:")
    print(
        df["is_rainy"]
        .value_counts()
        .sort_index()
    )

    print(f"\n{name} class percentages:")
    print(
        (
            df["is_rainy"]
            .value_counts(normalize=True)
            .sort_index()
            * 100
        ).round(4)
    )


def main():
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    print("Loading raw rainfall dataset...")

    raw_df = pd.read_csv(RAW_DATA_PATH)

    print("Raw shape:", raw_df.shape)
    print("Rain threshold:", RAIN_THRESHOLD, "mm")

    print("\nCreating 0.1 mm features...")

    features_df = create_features_01mm(raw_df)

    print("Feature shape:", features_df.shape)

    os.makedirs(
        os.path.dirname(FEATURE_OUTPUT_PATH),
        exist_ok=True
    )

    features_df.to_csv(
        FEATURE_OUTPUT_PATH,
        index=False
    )

    print(
        "\nFeature dataset saved to:",
        FEATURE_OUTPUT_PATH
    )

    features_df["Date"] = pd.to_datetime(
        features_df["Date"]
    )

    # Same chronological split as the original experiment.
    train_df = features_df[
        features_df["Date"].dt.year <= 1999
    ].copy()

    val_df = features_df[
        features_df["Date"].dt.year.between(
            2000,
            2011
        )
    ].copy()

    test_df = features_df[
        features_df["Date"].dt.year >= 2012
    ].copy()

    print("\nDataset split shapes")
    print("--------------------")
    print("Training   :", train_df.shape)
    print("Validation :", val_df.shape)
    print("Test       :", test_df.shape)

    print_distribution(train_df, "Training")
    print_distribution(val_df, "Validation")
    print_distribution(test_df, "Test")

    save_splits(
        train_df,
        val_df,
        test_df
    )

    print(
        "\n0.1 mm splits saved to:",
        SPLIT_OUTPUT_DIRECTORY
    )


if __name__ == "__main__":
    main()