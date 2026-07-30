"""Feature engineering: lags, rolling stats, cyclical, spatial."""
import pandas as pd
import numpy as np


def create_features(df):
    """
    Creates time-based, lag, rolling, and spatial features.
    """

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    # Time features
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["day"] = df["Date"].dt.day
    df["day_of_year"] = df["Date"].dt.dayofyear
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)


    # Cyclic Features
    # -----------------------------
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Sort by location and date before lag features
    df = df.sort_values(["FID", "Date"])


    # Lag Features
    # -----------------------------
    lags = [1, 2, 3, 5, 7, 14, 30]

    for lag in lags:
        df[f"lag_{lag}"] = (
            df.groupby("FID")["Rainfall_mm"].shift(lag)
        )

    # Rolling Statistics
    # -----------------------------
    windows = [3, 7, 14, 30]

    grouped = df.groupby("FID")["Rainfall_mm"]

    for window in windows:
        rolling = grouped.rolling(window)

        df[f"roll_mean_{window}"] = (
            rolling.mean().reset_index(level=0, drop=True)
        )

        df[f"roll_std_{window}"] = (
            rolling.std().reset_index(level=0, drop=True)
        )

        df[f"roll_max_{window}"] = (
            rolling.max().reset_index(level=0, drop=True)
        )

        df[f"roll_sum_{window}"] = (
            rolling.sum().reset_index(level=0, drop=True)
        )


    # Antecedent Rainfall Index (ARI)
    k = 0.8

    df["ARI"] = 0.0

    for fid in df["FID"].unique():

        mask = df["FID"] == fid

        rainfall = df.loc[mask, "Rainfall_mm"].values

        ari = []

        previous = 0

        for rain in rainfall:
            previous = k * previous + rain

            ari.append(previous)

        df.loc[mask, "ARI"] = ari


    # Binary Rain Indicators

    df["was_rainy_lag1"] = (df["lag_1"] > 0).astype(int)
    df["was_rainy_lag2"] = (df["lag_2"] > 0).astype(int)
    df["was_rainy_lag3"] = (df["lag_3"] > 0).astype(int)
    df["was_rainy_lag7"] = (df["lag_7"] > 0).astype(int)


    # Monsoon Indicator
    df["is_monsoon"] = (
        df["month"].isin([6, 7, 8, 9])
    ).astype(int)

    # Binary Target
    df["is_rainy"] = (
            df["Rainfall_mm"] > 0
    ).astype(int)

    # Remove rows created with NaN due to lag/rolling
    df = df.dropna()

    return df