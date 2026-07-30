import os
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.core.data_loader import load_data
from src.core.preprocessor import preprocess_data
from src.core.feature_engineer import create_features

from src.utils.data_splitter import split_dataset
from src.utils.data_splitter import save_splits
from src.utils.sequence30 import create_sequences

from src.models.deep_learning.tcn import TCNModel
from src.evaluation.metrics import evaluate_classification_model


def get_model_feature_columns(df):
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

    return [
        col for col in df.columns
        if col not in columns_to_drop
    ]


def scale_dataframes_for_tcn(train_df, val_df, test_df):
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


def save_tcn_results(tcn_val_results, tcn_test_results):
    os.makedirs("outputs/logs", exist_ok=True)

    results_df = pd.DataFrame([
        {
            k: v
            for k, v in tcn_val_results.items()
            if k != "confusion_matrix"
        },
        {
            k: v
            for k, v in tcn_test_results.items()
            if k != "confusion_matrix"
        }
    ])

    results_df.to_csv(
        "outputs/logs/tcn_results.csv",
        index=False
    )

    with open("outputs/logs/tcn_confusion_matrices.txt", "w") as f:
        f.write("TCN Validation Confusion Matrix\n")
        f.write(str(tcn_val_results["confusion_matrix"]))

        f.write("\n\nTCN Test Confusion Matrix\n")
        f.write(str(tcn_test_results["confusion_matrix"]))

    print("\nTCN results saved in outputs/logs/")


def main():
    df = load_data("data/raw/data.csv")
    print("Raw shape:", df.shape)

    clean_df = preprocess_data(df)
    print("Processed shape:", clean_df.shape)

    os.makedirs("data/processed", exist_ok=True)

    clean_df.to_csv(
        "data/processed/processed_rainfall.csv",
        index=False
    )

    feature_df = create_features(clean_df)
    print("Feature data shape:", feature_df.shape)

    os.makedirs("data/features", exist_ok=True)

    feature_df.to_csv(
        "data/features/rainfall_features.csv",
        index=False
    )

    print("Feature dataset saved successfully")

    train_df, val_df, test_df = split_dataset(feature_df)

    save_splits(train_df, val_df, test_df)

    print("\nDataset Split Summary")
    print("---------------------")
    print("Training   :", train_df.shape)
    print("Validation :", val_df.shape)
    print("Test       :", test_df.shape)

    print("\nScaling data for TCN...")

    train_scaled_df, val_scaled_df, test_scaled_df = scale_dataframes_for_tcn(
        train_df,
        val_df,
        test_df
    )

    print("Scaling completed.")

    print("\nCreating TCN sequences...")

    X_train, y_train = create_sequences(train_scaled_df)
    X_val, y_val = create_sequences(val_scaled_df)
    X_test, y_test = create_sequences(test_scaled_df)

    print("\nTCN Sequence Shapes")
    print("----------------------------")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val  :", X_val.shape)
    print("y_val  :", y_val.shape)

    print("X_test :", X_test.shape)
    print("y_test :", y_test.shape)

    tcn = TCNModel(
        input_size=X_train.shape[2],
        learning_rate=0.001,
        dropout_rate=0.2,
        batch_size=256,
        epochs=20,
        patience=3
    )

    print("\nTraining TCN baseline...")

    tcn.fit(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("TCN training completed.")

    print("\nPredicting with TCN...")

    tcn_val_pred = tcn.predict(X_val)
    tcn_test_pred = tcn.predict(X_test)

    tcn_val_prob = tcn.predict_proba(X_val)[:, 1]
    tcn_test_prob = tcn.predict_proba(X_test)[:, 1]

    print("TCN prediction completed.")

    tcn_val_results = evaluate_classification_model(
        "TCN Validation",
        y_val,
        tcn_val_pred,
        tcn_val_prob
    )

    tcn_test_results = evaluate_classification_model(
        "TCN Test",
        y_test,
        tcn_test_pred,
        tcn_test_prob
    )

    os.makedirs("outputs/models", exist_ok=True)

    tcn.save("outputs/models/tcn_baseline.pth")

    print("\nTCN model saved to outputs/models/tcn_baseline.pth")

    save_tcn_results(
        tcn_val_results,
        tcn_test_results
    )


if __name__ == "__main__":
    main()