"""Preprocessing: missing values, outliers, consistency."""
import pandas as pd


def preprocess_data(df):
    # make a copy so raw data is not changed
    df = df.copy()

    # convert Date column to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # remove duplicate rows
    df = df.drop_duplicates()

    # sort by date
    df = df.sort_values("Date")

    # handle missing values
    df = df.dropna()

    # remove impossible rainfall values
    df = df[df["Rainfall_mm"] >= 0]

    return df