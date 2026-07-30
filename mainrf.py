import pandas as pd

from src.core.data_loader import load_data
from src.core.preprocessor import preprocess_data
from src.core.feature_engineer import create_features
from src.analysis.eda import run_basic_eda
from src.utils.data_splitter import split_dataset
from src.utils.data_splitter import save_splits
from src.utils.sequence30 import create_sequences
from src.models.machine_learning.random_forest_model import RandomForestModel
from src.evaluation.metrics import evaluate_classification_model


def prepare_rf_data(df):
    """
    Prepare 2D data for Random Forest.

    Features of day t are used to predict rainfall on day t+1.
    """

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(["FID", "Date"]).reset_index(drop=True)

    # Next-day target
    df["target_next_day"] = df.groupby("FID")["is_rainy"].shift(-1)

    # Last day of each station has no next-day target
    df = df.dropna(subset=["target_next_day"])

    columns_to_drop = [
        "Date",
        "Rainfall_mm",
        "year",
        "month",
        "day",
        "day_of_year",
        "week_of_year",
        "is_rainy",
        "target_next_day"
    ]

    X = df.drop(columns=columns_to_drop)
    y = df["target_next_day"].astype(int)

    return X, y


def main():
    df = load_data("data/raw/data.csv")
    print("Raw shape:", df.shape)

    clean_df = preprocess_data(df)
    print("Processed shape:", clean_df.shape)

    clean_df.to_csv(
        "data/processed/processed_rainfall.csv",
        index=False
    )

    feature_df = create_features(clean_df)
    print("Feature data shape:", feature_df.shape)

    feature_df.to_csv(
        "data/features/rainfall_features.csv",
        index=False
    )

    print("Feature dataset saved successfully")

    # Keep EDA commented unless you want to regenerate figures
    # run_basic_eda(feature_df)
    # print("EDA figures saved successfully")

    train_df, val_df, test_df = split_dataset(feature_df)

    save_splits(train_df, val_df, test_df)

    print("\nDataset Split Summary")
    print("---------------------")
    print("Training   :", train_df.shape)
    print("Validation :", val_df.shape)
    print("Test       :", test_df.shape)

    # ----------------------------------
    # Create sequences for deep learning
    # ----------------------------------

    X_train, y_train = create_sequences(train_df)
    X_val, y_val = create_sequences(val_df)
    X_test, y_test = create_sequences(test_df)

    print("\nSequence Shapes")
    print("----------------------------")
    print("X_train :", X_train.shape)
    print("y_train :", y_train.shape)

    print("X_val   :", X_val.shape)
    print("y_val   :", y_val.shape)

    print("X_test  :", X_test.shape)
    print("y_test  :", y_test.shape)

    # ----------------------------------
    # Prepare data for Random Forest
    # ----------------------------------

    X_train_rf, y_train_rf = prepare_rf_data(train_df)
    X_val_rf, y_val_rf = prepare_rf_data(val_df)
    X_test_rf, y_test_rf = prepare_rf_data(test_df)

    print("\nRandom Forest Data Shapes")
    print("----------------------------")
    print("X_train_rf:", X_train_rf.shape)
    print("y_train_rf:", y_train_rf.shape)

    print("X_val_rf  :", X_val_rf.shape)
    print("y_val_rf  :", y_val_rf.shape)

    print("X_test_rf :", X_test_rf.shape)
    print("y_test_rf :", y_test_rf.shape)

    # ----------------------------------
    # Train Random Forest
    # ----------------------------------

    rf = RandomForestModel()

    print("\nTraining Random Forest...")
    rf.fit(X_train_rf, y_train_rf)
    print("Random Forest training completed.")

    # ----------------------------------
    # Predict using Random Forest
    # ----------------------------------

    print("\nPredicting with Random Forest...")

    val_pred = rf.predict(X_val_rf)
    test_pred = rf.predict(X_test_rf)

    val_prob = rf.predict_proba(X_val_rf)[:, 1]
    test_prob = rf.predict_proba(X_test_rf)[:, 1]

    print("Prediction completed.")

    # ----------------------------------
    # Evaluate Random Forest
    # ----------------------------------

    evaluate_classification_model(
        "Random Forest Validation",
        y_val_rf,
        val_pred,
        val_prob
    )

    evaluate_classification_model(
        "Random Forest Test",
        y_test_rf,
        test_pred,
        test_prob
    )


if __name__ == "__main__":
    main()