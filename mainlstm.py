import os
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.core.data_loader import load_data
from src.core.preprocessor import preprocess_data
from src.core.feature_engineer import create_features

from src.utils.data_splitter import split_dataset
from src.utils.data_splitter import save_splits
from src.utils.sequence30 import create_sequences

from src.models.deep_learning.lstm import LSTMBaselineModel
from src.evaluation.metrics import evaluate_classification_model


def get_model_feature_columns(df):
    """
    Returns the 37 input features used for model training.
    """

    columns_to_drop = [
        "Date",
        "Rainfall_mm",
        "year",
        "month",
        "day",
        "day_of_year",
        "week_of_year",
        "is_rainy"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in columns_to_drop
    ]

    return feature_columns


def scale_dataframes_for_lstm(train_df, val_df, test_df):
    """
    Scale only model input features.

    We fit scaler only on train data.
    Then we transform validation and test data using the same scaler.
    """

    feature_columns = get_model_feature_columns(train_df)

    scaler = StandardScaler()

    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_columns] = scaler.fit_transform(
        train_scaled[feature_columns]
    )

    val_scaled[feature_columns] = scaler.transform(
        val_scaled[feature_columns]
    )

    test_scaled[feature_columns] = scaler.transform(
        test_scaled[feature_columns]
    )

    return train_scaled, val_scaled, test_scaled


def save_lstm_results(lstm_val_results, lstm_test_results):
    """
    Save LSTM metrics and confusion matrices.
    """

    os.makedirs("outputs/logs", exist_ok=True)

    results_df = pd.DataFrame([
        {
            k: v
            for k, v in lstm_val_results.items()
            if k != "confusion_matrix"
        },
        {
            k: v
            for k, v in lstm_test_results.items()
            if k != "confusion_matrix"
        }
    ])

    results_df.to_csv(
        "outputs/logs/lstm_results.csv",
        index=False
    )

    with open("outputs/logs/lstm_confusion_matrices.txt", "w") as f:
        f.write("LSTM Validation Confusion Matrix\n")
        f.write(str(lstm_val_results["confusion_matrix"]))

        f.write("\n\nLSTM Test Confusion Matrix\n")
        f.write(str(lstm_test_results["confusion_matrix"]))

    print("\nLSTM results saved in outputs/logs/")


def main():
    # ----------------------------------
    # Load raw dataset
    # ----------------------------------

    df = load_data("data/raw/data.csv")
    print("Raw shape:", df.shape)

    # ----------------------------------
    # Preprocess data
    # ----------------------------------

    clean_df = preprocess_data(df)
    print("Processed shape:", clean_df.shape)

    os.makedirs("data/processed", exist_ok=True)

    clean_df.to_csv(
        "data/processed/processed_rainfall.csv",
        index=False
    )

    # ----------------------------------
    # Feature engineering
    # ----------------------------------

    feature_df = create_features(clean_df)
    print("Feature data shape:", feature_df.shape)

    os.makedirs("data/features", exist_ok=True)

    feature_df.to_csv(
        "data/features/rainfall_features.csv",
        index=False
    )

    print("Feature dataset saved successfully")

    # ----------------------------------
    # Train / Validation / Test split
    # ----------------------------------

    train_df, val_df, test_df = split_dataset(feature_df)

    save_splits(train_df, val_df, test_df)

    print("\nDataset Split Summary")
    print("---------------------")
    print("Training   :", train_df.shape)
    print("Validation :", val_df.shape)
    print("Test       :", test_df.shape)

    # ----------------------------------
    # Scale data for LSTM
    # ----------------------------------

    print("\nScaling data for LSTM...")

    train_scaled_df, val_scaled_df, test_scaled_df = scale_dataframes_for_lstm(
        train_df,
        val_df,
        test_df
    )

    print("Scaling completed.")

    # ----------------------------------
    # Create 30-day sequences
    # ----------------------------------

    print("\nCreating LSTM sequences...")

    X_train, y_train = create_sequences(train_scaled_df)
    X_val, y_val = create_sequences(val_scaled_df)
    X_test, y_test = create_sequences(test_scaled_df)

    print("\nLSTM Sequence Shapes")
    print("----------------------------")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val  :", X_val.shape)
    print("y_val  :", y_val.shape)

    print("X_test :", X_test.shape)
    print("y_test :", y_test.shape)

    # ----------------------------------
    # Train LSTM Baseline
    # ----------------------------------

    lstm = LSTMBaselineModel(
        input_size=X_train.shape[2],
        learning_rate=0.001,
        dropout_rate=0.3,
        batch_size=256,
        epochs=20,
        patience=3
    )

    print("\nTraining LSTM baseline...")

    lstm.fit(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("LSTM training completed.")

    # ----------------------------------
    # Predict using LSTM
    # ----------------------------------

    print("\nPredicting with LSTM...")

    lstm_val_pred = lstm.predict(X_val)
    lstm_test_pred = lstm.predict(X_test)

    lstm_val_prob = lstm.predict_proba(X_val)[:, 1]
    lstm_test_prob = lstm.predict_proba(X_test)[:, 1]

    print("LSTM prediction completed.")

    # ----------------------------------
    # Evaluate LSTM
    # ----------------------------------

    lstm_val_results = evaluate_classification_model(
        "LSTM Validation",
        y_val,
        lstm_val_pred,
        lstm_val_prob
    )

    lstm_test_results = evaluate_classification_model(
        "LSTM Test",
        y_test,
        lstm_test_pred,
        lstm_test_prob
    )

    # ----------------------------------
    # Save LSTM model and results
    # ----------------------------------

    os.makedirs("outputs/models", exist_ok=True)

    lstm.save("outputs/models/lstm_baseline.pth")

    print("\nLSTM model saved to outputs/models/lstm_baseline.pth")

    save_lstm_results(
        lstm_val_results,
        lstm_test_results
    )


if __name__ == "__main__":
    main()