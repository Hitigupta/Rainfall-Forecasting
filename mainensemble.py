import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score

from torch.utils.data import DataLoader

from src.core.features2 import create_features

from src.utils.sequence import (
    RainfallSequenceStore,
    RainfallPeriodSequenceDataset
)

from src.models.deep_learning.improvtcn import ImprovedTCNModel

from src.models.deep_learning.tcngru2 import (
    CompactGatedTCNGRUModel
)

from src.models.deep_learning.stacked import (
    StackedTCNGRUModel
)

from src.evaluation.metrics import evaluate_classification_model


RAW_DATA_PATH = Path("data/raw/data.csv")

IMPROVED_TCN_PATH = Path(
    "outputs/models/improved_tcn_60day.pth"
)

GATED_TCN_GRU_PATH = Path(
    "outputs/models/compact_gated_tcn_gru_60day.pth"
)

STACKED_TCN_GRU_PATH = Path(
    "outputs/models/stacked_tcn_gru_60day.pth"
)

OUTPUT_LOG_DIRECTORY = Path(
    "outputs/logs/ensemble_60day"
)

WINDOW_SIZE = 60
BATCH_SIZE = 128

TRAIN_END_YEAR = 1999
VALIDATION_START_YEAR = 2000
VALIDATION_END_YEAR = 2011
TEST_START_YEAR = 2012

NON_MODEL_COLUMNS = {
    "Date",
    "FID",
    "Rainfall_mm",
    "is_rainy",
    "year",
    "month",
    "day",
    "day_of_year",
    "day_of_week",
    "week_of_year"
}


def load_raw_data():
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


def get_feature_columns(df):
    feature_columns = [
        column
        for column in df.columns
        if column not in NON_MODEL_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No model input features found.")

    return feature_columns


def is_binary_feature(series):
    unique_values = series.dropna().unique()

    if len(unique_values) > 2:
        return False

    rounded_values = {
        round(float(value), 6)
        for value in unique_values
    }

    return rounded_values.issubset({0.0, 1.0})


def scale_features_using_training_only(df, feature_columns):
    print("\nScaling continuous features using training data only...")

    train_mask = df["Date"].dt.year <= TRAIN_END_YEAR

    if train_mask.sum() == 0:
        raise ValueError("No training rows found.")

    for column in feature_columns:
        train_series = df.loc[train_mask, column]

        if is_binary_feature(train_series):
            df[column] = df[column].astype(np.float32)
            continue

        mean = float(train_series.mean())
        std = float(train_series.std(ddof=0))

        if not np.isfinite(std) or std == 0.0:
            std = 1.0

        df[column] = (
            (df[column].astype(np.float32) - mean) / std
        ).astype(np.float32)

    return df


def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {path}"
        )

    return torch.load(
        path,
        map_location="cpu"
    )


def load_improved_tcn(input_size):
    checkpoint = load_checkpoint(IMPROVED_TCN_PATH)

    model = ImprovedTCNModel(
        input_size=input_size,
        learning_rate=0.0005,
        weight_decay=0.0001,
        epochs=1,
        patience=1
    )

    model.model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.model.eval()

    return model


def load_gated_tcn_gru(input_size):
    checkpoint = load_checkpoint(GATED_TCN_GRU_PATH)

    model = CompactGatedTCNGRUModel(
        input_size=input_size,
        learning_rate=0.0003,
        weight_decay=0.0003,
        epochs=1,
        patience=1
    )

    model.model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.model.eval()

    return model


def load_stacked_tcn_gru(input_size):
    checkpoint = load_checkpoint(STACKED_TCN_GRU_PATH)

    model = StackedTCNGRUModel(
        input_size=input_size,
        learning_rate=0.0003,
        weight_decay=0.0003,
        epochs=1,
        patience=1
    )

    model.model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.model.eval()

    return model


def find_best_threshold(y_true, probabilities, metric):
    if metric not in {"accuracy", "f1"}:
        raise ValueError("metric must be accuracy or f1.")

    best_threshold = 0.5
    best_score = -1.0

    records = []

    for threshold in np.arange(0.20, 0.801, 0.005):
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

        records.append(
            {
                "threshold": float(threshold),
                "score": float(score)
            }
        )

        if (
            score > best_score
            or (
                score == best_score
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            )
        ):
            best_score = float(score)
            best_threshold = float(threshold)

    return best_threshold, best_score, records


def search_best_ensemble_weights(
    y_validation,
    tcn_val_prob,
    gated_val_prob,
    stacked_val_prob
):
    """
    Searches weights using validation data only.

    We optimize validation accuracy first.
    The test set is not used for choosing weights.
    """

    best = {
        "score": -1.0,
        "threshold": 0.5,
        "weights": None,
        "probabilities": None
    }

    records = []

    # Coarse but enough. Step 0.05.
    weight_values = np.arange(0.0, 1.001, 0.05)

    for w_tcn in weight_values:
        for w_gated in weight_values:
            w_stacked = 1.0 - w_tcn - w_gated

            if w_stacked < -1e-9:
                continue

            if w_stacked < 0:
                w_stacked = 0.0

            ensemble_prob = (
                w_tcn * tcn_val_prob
                + w_gated * gated_val_prob
                + w_stacked * stacked_val_prob
            )

            threshold, score, _ = find_best_threshold(
                y_validation,
                ensemble_prob,
                metric="accuracy"
            )

            records.append(
                {
                    "w_tcn": float(w_tcn),
                    "w_gated_tcn_gru": float(w_gated),
                    "w_stacked_tcn_gru": float(w_stacked),
                    "threshold": float(threshold),
                    "validation_accuracy": float(score)
                }
            )

            if score > best["score"]:
                best = {
                    "score": float(score),
                    "threshold": float(threshold),
                    "weights": (
                        float(w_tcn),
                        float(w_gated),
                        float(w_stacked)
                    ),
                    "probabilities": ensemble_prob
                }

    return best, records


def save_probability_file(
    name,
    y_true,
    probabilities
):
    OUTPUT_LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame(
        {
            "y_true": y_true.astype(int),
            "probability_rain": probabilities
        }
    )

    df.to_csv(
        OUTPUT_LOG_DIRECTORY / name,
        index=False
    )


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    raw_df = load_raw_data()

    print("\nCreating improved rainfall features...")

    feature_df = create_features(
        raw_df,
        rain_threshold=0.0
    )

    del raw_df
    gc.collect()

    print("Feature data shape:", feature_df.shape)
    print("Number of stations:", feature_df["FID"].nunique())
    print(
        "Rainy-class proportion:",
        round(float(feature_df["is_rainy"].mean()), 4)
    )

    feature_columns = get_feature_columns(feature_df)

    print("Number of input features:", len(feature_columns))

    feature_df = scale_features_using_training_only(
        feature_df,
        feature_columns
    )

    print("\nBuilding sequence store...")

    sequence_store = RainfallSequenceStore(
        feature_df,
        feature_columns
    )

    del feature_df
    gc.collect()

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
        "Validation:",
        (len(validation_dataset), WINDOW_SIZE, len(feature_columns))
    )
    print(
        "Test:",
        (len(test_dataset), WINDOW_SIZE, len(feature_columns))
    )

    use_pin_memory = torch.cuda.is_available()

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

    y_validation = validation_dataset.get_targets()
    y_test = test_dataset.get_targets()

    print("\nLoading trained models...")

    improved_tcn = load_improved_tcn(
        input_size=len(feature_columns)
    )

    gated_tcn_gru = load_gated_tcn_gru(
        input_size=len(feature_columns)
    )

    stacked_tcn_gru = load_stacked_tcn_gru(
        input_size=len(feature_columns)
    )

    print("\nGenerating validation probabilities...")

    tcn_val_prob = improved_tcn.predict_proba_loader(
        validation_loader
    )[:, 1]

    gated_val_prob = gated_tcn_gru.predict_proba_loader(
        validation_loader
    )[:, 1]

    stacked_val_prob = stacked_tcn_gru.predict_proba_loader(
        validation_loader
    )[:, 1]

    print("\nSearching ensemble weights on validation set...")

    best_ensemble, weight_records = search_best_ensemble_weights(
        y_validation,
        tcn_val_prob,
        gated_val_prob,
        stacked_val_prob
    )

    w_tcn, w_gated, w_stacked = best_ensemble["weights"]
    best_threshold = best_ensemble["threshold"]

    print("\nBest validation ensemble")
    print("------------------------")
    print("w_tcn:", round(w_tcn, 3))
    print("w_gated_tcn_gru:", round(w_gated, 3))
    print("w_stacked_tcn_gru:", round(w_stacked, 3))
    print("Best validation threshold:", round(best_threshold, 3))
    print("Best validation accuracy:", round(best_ensemble["score"], 6))

    validation_ensemble_prob = (
        w_tcn * tcn_val_prob
        + w_gated * gated_val_prob
        + w_stacked * stacked_val_prob
    )

    validation_predictions = (
        validation_ensemble_prob >= best_threshold
    ).astype(np.int8)

    validation_result = evaluate_classification_model(
        "60-day Ensemble Validation — validation-selected weights and threshold",
        y_validation,
        validation_predictions,
        validation_ensemble_prob
    )

    print("\nGenerating test probabilities...")

    tcn_test_prob = improved_tcn.predict_proba_loader(
        test_loader
    )[:, 1]

    gated_test_prob = gated_tcn_gru.predict_proba_loader(
        test_loader
    )[:, 1]

    stacked_test_prob = stacked_tcn_gru.predict_proba_loader(
        test_loader
    )[:, 1]

    test_ensemble_prob = (
        w_tcn * tcn_test_prob
        + w_gated * gated_test_prob
        + w_stacked * stacked_test_prob
    )

    test_predictions = (
        test_ensemble_prob >= best_threshold
    ).astype(np.int8)

    test_result = evaluate_classification_model(
        "60-day Ensemble Test — validation-selected weights and threshold",
        y_test,
        test_predictions,
        test_ensemble_prob
    )

    OUTPUT_LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(weight_records).to_csv(
        OUTPUT_LOG_DIRECTORY / "ensemble_weight_search.csv",
        index=False
    )

    pd.DataFrame(
        [
            {
                "split": "Validation",
                "w_tcn": w_tcn,
                "w_gated_tcn_gru": w_gated,
                "w_stacked_tcn_gru": w_stacked,
                "threshold": best_threshold,
                **{
                    key: value
                    for key, value in validation_result.items()
                    if key != "confusion_matrix"
                }
            },
            {
                "split": "Test",
                "w_tcn": w_tcn,
                "w_gated_tcn_gru": w_gated,
                "w_stacked_tcn_gru": w_stacked,
                "threshold": best_threshold,
                **{
                    key: value
                    for key, value in test_result.items()
                    if key != "confusion_matrix"
                }
            }
        ]
    ).to_csv(
        OUTPUT_LOG_DIRECTORY / "ensemble_results.csv",
        index=False
    )

    with open(
        OUTPUT_LOG_DIRECTORY / "ensemble_confusion_matrices.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("Validation confusion matrix\n")
        file.write(str(validation_result["confusion_matrix"]))

        file.write("\n\nTest confusion matrix\n")
        file.write(str(test_result["confusion_matrix"]))

    save_probability_file(
        "validation_ensemble_probabilities.csv",
        y_validation,
        validation_ensemble_prob
    )

    save_probability_file(
        "test_ensemble_probabilities.csv",
        y_test,
        test_ensemble_prob
    )

    metadata = {
        "model": "Weighted ensemble",
        "target": "Rainfall_mm > 0",
        "window_size": WINDOW_SIZE,
        "weights": {
            "improved_tcn": w_tcn,
            "gated_tcn_gru": w_gated,
            "stacked_tcn_gru": w_stacked
        },
        "threshold": best_threshold,
        "chosen_using": "validation accuracy",
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns
    }

    with open(
        OUTPUT_LOG_DIRECTORY / "ensemble_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2
        )

    print("\nSaved ensemble logs to:", OUTPUT_LOG_DIRECTORY)


if __name__ == "__main__":
    main()