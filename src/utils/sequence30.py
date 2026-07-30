import numpy as np


def create_sequences(df, window_size=30):
    """
    Creates sequences for deep learning models.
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

    X = []
    y = []

    for fid in df["FID"].unique():

        station_df = (
            df[df["FID"] == fid]
        ).sort_values("Date").reset_index(drop=True)

        features = station_df[feature_columns].values
        target = station_df["is_rainy"].values

        for i in range(len(station_df) - window_size):
            X.append(features[i:i + window_size])
            y.append(target[i + window_size])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)