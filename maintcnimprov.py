import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from torch.utils.data import DataLoader

from src.core.features2 import create_features

from src.utils.sequence import (
    RainfallSequenceStore,
    RainfallPeriodSequenceDataset
)

from src.models.deep_learning.improvtcn import (
    ImprovedTCNModel
)

from src.evaluation.metrics import (
    evaluate_classification_model
)


RAW_DATA_PATH = Path("data/raw/data.csv")

OUTPUT_MODEL_PATH = Path(
    "outputs/models/improved_tcn_60day.pth"
)

OUTPUT_LOG_DIRECTORY = Path(
    "outputs/logs/improved_tcn"
)

WINDOW_SIZE = 60
BATCH_SIZE = 64

TRAIN_END_YEAR = 1999
VALIDATION_START_YEAR = 2000
VALIDATION_END_YEAR = 2011
TEST_START_YEAR = 2012


NON_MODEL_COLUMNS = {
    "Date",
    "FID",
    "Rainfall_mm",
    "is_rainy",

    # Raw calendar values are removed because cyclic versions
    # are already available.
    "year",
    "month",
    "day",
    "day_of_year",
    "day_of_week",
    "week_of_year"
}


def load_raw_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    print("\nLoading raw rainfall data...")

    df = pd.read_csv(
        RAW_DATA_PATH,
        parse_dates=["Date"]
    )

    print("Raw data shape:", df.shape)

    return df


def get_feature_columns(
    df: pd.DataFrame
) -> list[str]:
    feature_columns = [
        column
        for column in df.columns
        if column not in NON_MODEL_COLUMNS
    ]

    if not feature_columns:
        raise ValueError(
            "No model input features were found."
        )

    return feature_columns


def is_binary_feature(
    series: pd.Series
) -> bool:
    unique_values = (
        series
        .dropna()
        .unique()
    )

    if len(unique_values) > 2:
        return False

    rounded_values = {
        round(float(value), 6)
        for value in unique_values
    }

    return rounded_values.issubset(
        {0.0, 1.0}
    )


def scale_features_using_training_only(
    df: pd.DataFrame,
    feature_columns: list[str]
):
    """
    Scales continuous features column by column.

    Mean and standard deviation are calculated only from
    training-period rows.
    """

    print("\nScaling continuous features using training data only...")

    train_mask = (
        df["Date"].dt.year
        <= TRAIN_END_YEAR
    )

    if train_mask.sum() == 0:
        raise ValueError(
            "No rows were found in the training period."
        )

    scaler_statistics = {}
    binary_columns = []
    continuous_columns = []

    for column in feature_columns:
        train_series = df.loc[
            train_mask,
            column
        ]

        if is_binary_feature(train_series):
            binary_columns.append(column)

            df[column] = (
                df[column]
                .astype(np.float32)
            )

            continue

        mean = float(train_series.mean())
        standard_deviation = float(
            train_series.std(ddof=0)
        )

        if (
            not np.isfinite(standard_deviation)
            or standard_deviation == 0.0
        ):
            standard_deviation = 1.0

        df[column] = (
            (
                df[column].astype(np.float32)
                - mean
            )
            /
            standard_deviation
        ).astype(np.float32)

        scaler_statistics[column] = {
            "mean": mean,
            "standard_deviation": standard_deviation
        }

        continuous_columns.append(column)

    print(
        "Binary/unscaled features:",
        len(binary_columns)
    )

    print(
        "Continuous/scaled features:",
        len(continuous_columns)
    )

    return (
        df,
        scaler_statistics,
        binary_columns,
        continuous_columns
    )


def find_best_validation_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    metric: str
):
    if metric not in {
        "accuracy",
        "f1"
    }:
        raise ValueError(
            "metric must be 'accuracy' or 'f1'."
        )

    threshold_records = []

    for threshold in np.arange(
        0.20,
        0.801,
        0.005
    ):
        predictions = (
            probabilities >= threshold
        ).astype(np.int8)

        if metric == "accuracy":
            score = accuracy_score(
                y_true,
                predictions
            )
        else:
            score = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

        threshold_records.append(
            (
                float(threshold),
                float(score)
            )
        )

    # In a tie, prefer a threshold closer to 0.5.
    best_threshold, best_score = max(
        threshold_records,
        key=lambda item: (
            item[1],
            -abs(item[0] - 0.5)
        )
    )

    return (
        best_threshold,
        best_score,
        threshold_records
    )


def result_without_confusion_matrix(
    result: dict
) -> dict:
    return {
        key: value
        for key, value in result.items()
        if key != "confusion_matrix"
    }


def save_outputs(
    model: ImprovedTCNModel,
    feature_columns: list[str],
    scaler_statistics: dict,
    binary_columns: list[str],
    continuous_columns: list[str],
    accuracy_threshold: float,
    f1_threshold: float,
    threshold_records: list,
    validation_default_result: dict,
    validation_tuned_result: dict,
    test_default_result: dict,
    test_tuned_result: dict
):
    OUTPUT_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(
        path=str(OUTPUT_MODEL_PATH),
        feature_columns=feature_columns,
        window_size=WINDOW_SIZE,
        threshold=accuracy_threshold
    )

    pd.DataFrame(
        model.training_history
    ).to_csv(
        OUTPUT_LOG_DIRECTORY
        / "training_history.csv",
        index=False
    )

    pd.DataFrame(
        threshold_records,
        columns=[
            "threshold",
            "validation_accuracy"
        ]
    ).to_csv(
        OUTPUT_LOG_DIRECTORY
        / "accuracy_threshold_search.csv",
        index=False
    )

    result_rows = []

    result_configurations = [
        (
            "Validation",
            "Default 0.5",
            0.5,
            validation_default_result
        ),
        (
            "Validation",
            "Validation-tuned accuracy",
            accuracy_threshold,
            validation_tuned_result
        ),
        (
            "Test",
            "Default 0.5",
            0.5,
            test_default_result
        ),
        (
            "Test",
            "Validation-tuned accuracy",
            accuracy_threshold,
            test_tuned_result
        )
    ]

    for (
        split_name,
        threshold_type,
        threshold,
        result
    ) in result_configurations:
        row = result_without_confusion_matrix(
            result
        )

        row["split"] = split_name
        row["threshold_type"] = threshold_type
        row["threshold"] = threshold

        result_rows.append(row)

    pd.DataFrame(
        result_rows
    ).to_csv(
        OUTPUT_LOG_DIRECTORY
        / "improved_tcn_results.csv",
        index=False
    )

    with open(
        OUTPUT_LOG_DIRECTORY
        / "confusion_matrices.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(
            "Validation — threshold 0.5\n"
        )
        file.write(
            str(
                validation_default_result[
                    "confusion_matrix"
                ]
            )
        )

        file.write(
            "\n\nValidation — tuned threshold\n"
        )
        file.write(
            str(
                validation_tuned_result[
                    "confusion_matrix"
                ]
            )
        )

        file.write(
            "\n\nTest — threshold 0.5\n"
        )
        file.write(
            str(
                test_default_result[
                    "confusion_matrix"
                ]
            )
        )

        file.write(
            "\n\nTest — tuned threshold\n"
        )
        file.write(
            str(
                test_tuned_result[
                    "confusion_matrix"
                ]
            )
        )

    metadata = {
        "window_size": WINDOW_SIZE,
        "batch_size": BATCH_SIZE,
        "train_end_year": TRAIN_END_YEAR,
        "validation_start_year": VALIDATION_START_YEAR,
        "validation_end_year": VALIDATION_END_YEAR,
        "test_start_year": TEST_START_YEAR,
        "accuracy_threshold": accuracy_threshold,
        "f1_threshold": f1_threshold,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "binary_columns": binary_columns,
        "continuous_columns": continuous_columns,
        "scaler_statistics": scaler_statistics
    }

    with open(
        OUTPUT_LOG_DIRECTORY
        / "experiment_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2
        )

    print(
        "\nModel saved to:",
        OUTPUT_MODEL_PATH
    )

    print(
        "Logs saved to:",
        OUTPUT_LOG_DIRECTORY
    )


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    # ---------------------------------------------------------
    # Load and engineer features
    # ---------------------------------------------------------

    raw_df = load_raw_data()

    print("\nCreating improved rainfall features...")

    feature_df = create_features(
        raw_df,
        rain_threshold=0.0
    )

    del raw_df
    gc.collect()

    print(
        "Improved feature data shape:",
        feature_df.shape
    )

    print(
        "Date range:",
        feature_df["Date"].min(),
        "to",
        feature_df["Date"].max()
    )

    print(
        "Number of stations:",
        feature_df["FID"].nunique()
    )

    print(
        "Rainy-class proportion:",
        round(
            float(
                feature_df["is_rainy"].mean()
            ),
            4
        )
    )

    feature_columns = get_feature_columns(
        feature_df
    )

    print(
        "Number of model input features:",
        len(feature_columns)
    )

    print("\nModel features:")

    for column in feature_columns:
        print(" -", column)

    # ---------------------------------------------------------
    # Training-only scaling
    # ---------------------------------------------------------

    (
        feature_df,
        scaler_statistics,
        binary_columns,
        continuous_columns
    ) = scale_features_using_training_only(
        feature_df,
        feature_columns
    )

    # ---------------------------------------------------------
    # Shared station-level sequence store
    # ---------------------------------------------------------

    print("\nBuilding shared sequence store...")

    sequence_store = RainfallSequenceStore(
        feature_df,
        feature_columns
    )

    del feature_df
    gc.collect()

    # ---------------------------------------------------------
    # Target-period datasets
    # ---------------------------------------------------------

    train_dataset = RainfallPeriodSequenceDataset(
        store=sequence_store,
        window_size=WINDOW_SIZE,
        target_start_year=None,
        target_end_year=TRAIN_END_YEAR
    )

    validation_dataset = RainfallPeriodSequenceDataset(
        store=sequence_store,
        window_size=WINDOW_SIZE,
        target_start_year=VALIDATION_START_YEAR,
        target_end_year=VALIDATION_END_YEAR
    )

    test_dataset = RainfallPeriodSequenceDataset(
        store=sequence_store,
        window_size=WINDOW_SIZE,
        target_start_year=TEST_START_YEAR,
        target_end_year=None
    )

    print("\nSequence summary")
    print("----------------")
    print(
        "Train:",
        (
            len(train_dataset),
            WINDOW_SIZE,
            len(feature_columns)
        )
    )

    print(
        "Validation:",
        (
            len(validation_dataset),
            WINDOW_SIZE,
            len(feature_columns)
        )
    )

    print(
        "Test:",
        (
            len(test_dataset),
            WINDOW_SIZE,
            len(feature_columns)
        )
    )

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin_memory
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin_memory
    )

    # ---------------------------------------------------------
    # Train improved TCN
    # ---------------------------------------------------------

    model = ImprovedTCNModel(
        input_size=len(feature_columns),
        learning_rate=0.0005,
        weight_decay=0.0001,
        epochs=30,
        patience=5
    )

    print("\nTraining improved 60-day TCN...")

    model.fit_loader(
        train_loader,
        validation_loader
    )

    print("\nTraining completed.")

    # ---------------------------------------------------------
    # Generate validation probabilities
    # ---------------------------------------------------------

    print("\nGenerating validation probabilities...")

    validation_probabilities = (
        model.predict_proba_loader(
            validation_loader
        )[:, 1]
    )

    y_validation = (
        validation_dataset.get_targets()
    )

    # ---------------------------------------------------------
    # Validation-only threshold selection
    # ---------------------------------------------------------

    (
        best_accuracy_threshold,
        best_validation_accuracy,
        accuracy_threshold_records
    ) = find_best_validation_threshold(
        y_validation,
        validation_probabilities,
        metric="accuracy"
    )

    (
        best_f1_threshold,
        best_validation_f1,
        _
    ) = find_best_validation_threshold(
        y_validation,
        validation_probabilities,
        metric="f1"
    )

    print(
        "\nBest validation accuracy threshold:",
        round(best_accuracy_threshold, 3)
    )

    print(
        "Best validation accuracy:",
        round(best_validation_accuracy, 6)
    )

    print(
        "Best validation F1 threshold:",
        round(best_f1_threshold, 3)
    )

    print(
        "Best validation F1:",
        round(best_validation_f1, 6)
    )

    validation_predictions_default = (
        validation_probabilities >= 0.5
    ).astype(np.int8)

    validation_predictions_tuned = (
        validation_probabilities
        >= best_accuracy_threshold
    ).astype(np.int8)

    validation_default_result = (
        evaluate_classification_model(
            "Improved TCN Validation — threshold 0.5",
            y_validation,
            validation_predictions_default,
            validation_probabilities
        )
    )

    validation_tuned_result = (
        evaluate_classification_model(
            "Improved TCN Validation — tuned threshold",
            y_validation,
            validation_predictions_tuned,
            validation_probabilities
        )
    )

    # ---------------------------------------------------------
    # Test evaluation
    # ---------------------------------------------------------

    print("\nGenerating test probabilities...")

    test_probabilities = (
        model.predict_proba_loader(
            test_loader
        )[:, 1]
    )

    y_test = test_dataset.get_targets()

    test_predictions_default = (
        test_probabilities >= 0.5
    ).astype(np.int8)

    # The threshold comes from validation, not test.
    test_predictions_tuned = (
        test_probabilities
        >= best_accuracy_threshold
    ).astype(np.int8)

    test_default_result = (
        evaluate_classification_model(
            "Improved TCN Test — threshold 0.5",
            y_test,
            test_predictions_default,
            test_probabilities
        )
    )

    test_tuned_result = (
        evaluate_classification_model(
            "Improved TCN Test — validation-tuned threshold",
            y_test,
            test_predictions_tuned,
            test_probabilities
        )
    )

    # ---------------------------------------------------------
    # Save everything
    # ---------------------------------------------------------

    save_outputs(
        model=model,
        feature_columns=feature_columns,
        scaler_statistics=scaler_statistics,
        binary_columns=binary_columns,
        continuous_columns=continuous_columns,
        accuracy_threshold=best_accuracy_threshold,
        f1_threshold=best_f1_threshold,
        threshold_records=accuracy_threshold_records,
        validation_default_result=validation_default_result,
        validation_tuned_result=validation_tuned_result,
        test_default_result=test_default_result,
        test_tuned_result=test_tuned_result
    )


if __name__ == "__main__":
    main()