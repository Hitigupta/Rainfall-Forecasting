import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Date",
    "FID",
    "Lat",
    "Lon",
    "Rainfall_mm"
}


def _compute_ari(series: pd.Series, decay: float = 0.8) -> pd.Series:
    """
    Antecedent Rainfall Index calculated using data up to the current day.

    ARI(t) = Rainfall(t) + decay * ARI(t-1)
    """

    rainfall = series.to_numpy(dtype=np.float32)
    result = np.zeros(len(rainfall), dtype=np.float32)

    previous_ari = 0.0

    for index, value in enumerate(rainfall):
        current_ari = float(value) + decay * previous_ari
        result[index] = current_ari
        previous_ari = current_ari

    return pd.Series(result, index=series.index)


def _consecutive_streak(
    series: pd.Series,
    target_value: int
) -> pd.Series:
    """
    Returns the current consecutive run length of target_value.
    """

    block_id = series.ne(series.shift()).cumsum()

    streak = (
        series.groupby(block_id)
        .cumcount()
        .add(1)
    )

    streak = streak.where(
        series.eq(target_value),
        0
    )

    return streak.astype(np.float32)


def _days_since_last_rain(series: pd.Series) -> pd.Series:
    """
    Number of days since the most recent rainy day.

    A current rainy day has value 0.
    Values before the first observed rainy day are capped at 365.
    """

    rain_flags = series.to_numpy(dtype=np.int8)
    result = np.zeros(len(rain_flags), dtype=np.float32)

    last_rain_index = None

    for index, value in enumerate(rain_flags):
        if value == 1:
            last_rain_index = index
            result[index] = 0.0
        elif last_rain_index is None:
            result[index] = 365.0
        else:
            result[index] = min(
                float(index - last_rain_index),
                365.0
            )

    return pd.Series(result, index=series.index)


def create_features(
    df: pd.DataFrame,
    rain_threshold: float = 0.0
) -> pd.DataFrame:
    """
    Creates leakage-safe features for next-day binary rainfall prediction.

    Row t contains information available through day t.
    Sequence creation later uses rows through day t to predict day t+1.
    """

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = df.copy()

    # ---------------------------------------------------------
    # Basic cleaning and sorting
    # ---------------------------------------------------------

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    numeric_columns = [
        "FID",
        "Lat",
        "Lon",
        "Rainfall_mm"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "Date",
            "FID",
            "Lat",
            "Lon",
            "Rainfall_mm"
        ]
    )

    # Negative rainfall is physically invalid.
    df = df[df["Rainfall_mm"] >= 0].copy()

    df = (
        df.sort_values(["FID", "Date"])
        .drop_duplicates(["FID", "Date"], keep="last")
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------
    # Calendar features
    # ---------------------------------------------------------

    df["year"] = df["Date"].dt.year.astype(np.int16)
    df["month"] = df["Date"].dt.month.astype(np.int8)
    df["day"] = df["Date"].dt.day.astype(np.int8)
    df["day_of_year"] = df["Date"].dt.dayofyear.astype(np.int16)
    df["day_of_week"] = df["Date"].dt.dayofweek.astype(np.int8)

    df["week_of_year"] = (
        df["Date"]
        .dt.isocalendar()
        .week
        .astype(np.int16)
    )

    # ---------------------------------------------------------
    # Cyclic calendar features
    # ---------------------------------------------------------

    df["doy_sin"] = np.sin(
        2.0 * np.pi * df["day_of_year"] / 365.25
    ).astype(np.float32)

    df["doy_cos"] = np.cos(
        2.0 * np.pi * df["day_of_year"] / 365.25
    ).astype(np.float32)

    df["month_sin"] = np.sin(
        2.0 * np.pi * df["month"] / 12.0
    ).astype(np.float32)

    df["month_cos"] = np.cos(
        2.0 * np.pi * df["month"] / 12.0
    ).astype(np.float32)

    df["dow_sin"] = np.sin(
        2.0 * np.pi * df["day_of_week"] / 7.0
    ).astype(np.float32)

    df["dow_cos"] = np.cos(
        2.0 * np.pi * df["day_of_week"] / 7.0
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Current-day rainfall state
    # ---------------------------------------------------------

    df["rain_today"] = df["Rainfall_mm"].astype(np.float32)

    df["rain_today_flag"] = (
        df["Rainfall_mm"] > rain_threshold
    ).astype(np.float32)

    # Current-row label. During sequence creation, the label from
    # the following row becomes the next-day target.
    df["is_rainy"] = df["rain_today_flag"].astype(np.float32)

    rainfall_group = df.groupby(
        "FID",
        sort=False,
        group_keys=False
    )

    # ---------------------------------------------------------
    # Rainfall lags
    # ---------------------------------------------------------

    lag_periods = [1, 2, 3, 5, 7, 14, 30]

    for lag in lag_periods:
        df[f"lag_{lag}"] = (
            rainfall_group["Rainfall_mm"]
            .shift(lag)
            .astype(np.float32)
        )

    # ---------------------------------------------------------
    # Rolling rainfall features
    #
    # These include rainfall through the current day t.
    # They are valid when predicting day t+1.
    # ---------------------------------------------------------

    rolling_windows = [3, 7, 14, 30]

    for window in rolling_windows:
        df[f"roll_mean_{window}"] = (
            rainfall_group["Rainfall_mm"]
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )
            .astype(np.float32)
        )

        df[f"roll_std_{window}"] = (
            rainfall_group["Rainfall_mm"]
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window
                ).std()
            )
            .astype(np.float32)
        )

        df[f"roll_max_{window}"] = (
            rainfall_group["Rainfall_mm"]
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window
                ).max()
            )
            .astype(np.float32)
        )

        df[f"roll_sum_{window}"] = (
            rainfall_group["Rainfall_mm"]
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window
                ).sum()
            )
            .astype(np.float32)
        )

    # ---------------------------------------------------------
    # Rain-frequency features
    # ---------------------------------------------------------

    for window in [3, 7, 14, 30]:
        df[f"rain_frequency_{window}"] = (
            rainfall_group["rain_today_flag"]
            .transform(
                lambda values: values.rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )
            .astype(np.float32)
        )

    # ---------------------------------------------------------
    # Exponentially weighted rainfall
    # ---------------------------------------------------------

    for span in [3, 7, 14, 30]:
        df[f"ewm_rain_{span}"] = (
            rainfall_group["Rainfall_mm"]
            .transform(
                lambda values: values.ewm(
                    span=span,
                    adjust=False
                ).mean()
            )
            .astype(np.float32)
        )

    # ---------------------------------------------------------
    # Previous rainy-day indicators
    # ---------------------------------------------------------

    for lag in [1, 2, 3, 7, 14]:
        df[f"was_rainy_lag{lag}"] = (
            rainfall_group["rain_today_flag"]
            .shift(lag)
            .astype(np.float32)
        )

    # ---------------------------------------------------------
    # Rainfall-state and trend features
    # ---------------------------------------------------------

    df["rain_change_1"] = (
        df["rain_today"] - df["lag_1"]
    ).astype(np.float32)

    df["rain_trend_3"] = (
        df["rain_today"] - df["lag_3"]
    ).astype(np.float32)

    df["rain_trend_7"] = (
        df["rain_today"] - df["lag_7"]
    ).astype(np.float32)

    df["rain_ratio_7_30"] = (
        (df["roll_sum_7"] + 0.001)
        /
        (df["roll_sum_30"] + 0.001)
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Antecedent Rainfall Index
    # ---------------------------------------------------------

    df["ARI"] = (
        rainfall_group["Rainfall_mm"]
        .transform(
            lambda values: _compute_ari(
                values,
                decay=0.8
            )
        )
        .astype(np.float32)
    )

    # ---------------------------------------------------------
    # Wet/dry streak features
    # ---------------------------------------------------------

    df["consecutive_rainy_days"] = (
        rainfall_group["rain_today_flag"]
        .transform(
            lambda values: _consecutive_streak(
                values,
                target_value=1
            )
        )
        .astype(np.float32)
    )

    df["consecutive_dry_days"] = (
        rainfall_group["rain_today_flag"]
        .transform(
            lambda values: _consecutive_streak(
                values,
                target_value=0
            )
        )
        .astype(np.float32)
    )

    df["days_since_last_rain"] = (
        rainfall_group["rain_today_flag"]
        .transform(_days_since_last_rain)
        .astype(np.float32)
    )

    # ---------------------------------------------------------
    # Monsoon indicator
    # ---------------------------------------------------------

    df["is_monsoon"] = (
        df["month"].between(6, 9)
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Station one-hot encoding
    #
    # Keep FID for grouping, but do not use raw FID as a numerical
    # input feature.
    # ---------------------------------------------------------

    station_columns = pd.get_dummies(
        df["FID"].astype(str),
        prefix="station",
        dtype=np.float32
    )

    df = pd.concat(
        [df, station_columns],
        axis=1
    )

    # ---------------------------------------------------------
    # Remove rows made incomplete by lag and rolling operations
    # ---------------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = (
        df.dropna()
        .reset_index(drop=True)
    )

    return df