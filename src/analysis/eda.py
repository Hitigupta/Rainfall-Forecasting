"""EDA: decomposition, ACF/PACF, stationarity."""
import matplotlib.pyplot as plt
import pandas as pd
import os
import seaborn as sns

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

import os

def ensure_output_dir():
    os.makedirs("outputs/figures", exist_ok=True)

def plot_rainfall_distribution(df):
    plt.figure(figsize=(8, 5))
    plt.hist(df["Rainfall_mm"], bins=50)
    plt.title("Rainfall Distribution")
    plt.xlabel("Rainfall (mm)")
    plt.ylabel("Frequency")
    plt.savefig("outputs/figures/rainfall_distribution.png")
    plt.close()


def plot_monthly_average_rainfall(df):
    monthly_avg = df.groupby("month")["Rainfall_mm"].mean()

    plt.figure(figsize=(8, 5))
    monthly_avg.plot(kind="bar")
    plt.title("Monthly Average Rainfall")
    plt.xlabel("Month")
    plt.ylabel("Average Rainfall (mm)")
    plt.savefig("outputs/figures/monthly_average_rainfall.png")
    plt.close()


def plot_time_series(df):
    daily_rainfall = df.groupby("Date")["Rainfall_mm"].mean()

    plt.figure(figsize=(12, 5))
    plt.plot(daily_rainfall.index, daily_rainfall.values)
    plt.title("Average Rainfall Over Time")
    plt.xlabel("Date")
    plt.ylabel("Average Rainfall (mm)")
    plt.savefig("outputs/figures/rainfall_time_series.png")
    plt.close()

def plot_correlation_heatmap(df):
    ensure_output_dir()

    numeric_df = df.select_dtypes(include=["number"])

    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.savefig("outputs/figures/correlation_heatmap.png")
    plt.close()

def plot_acf_graph(df):
    ensure_output_dir()

    daily_rainfall = df.groupby("Date")["Rainfall_mm"].mean()

    plt.figure(figsize=(10, 5))
    plot_acf(daily_rainfall, lags=40)
    plt.title("ACF Plot")
    plt.savefig("outputs/figures/acf_plot.png")
    plt.close()

def plot_pacf_graph(df):
    ensure_output_dir()

    daily_rainfall = df.groupby("Date")["Rainfall_mm"].mean()

    plt.figure(figsize=(10, 5))
    plot_pacf(daily_rainfall, lags=40, method="ywm")
    plt.title("PACF Plot")
    plt.savefig("outputs/figures/pacf_plot.png")
    plt.close()

def adf_stationarity_test(df):
    ensure_output_dir()

    daily_rainfall = df.groupby("Date")["Rainfall_mm"].mean()

    result = adfuller(daily_rainfall)

    with open("outputs/figures/adf_stationarity_result.txt", "w") as f:
        f.write("ADF Stationarity Test\n")
        f.write("=====================\n")
        f.write(f"ADF Statistic: {result[0]}\n")
        f.write(f"p-value: {result[1]}\n")
        f.write(f"Critical Values:\n")

        for key, value in result[4].items():
            f.write(f"{key}: {value}\n")

        if result[1] <= 0.05:
            f.write("\nConclusion: Series is likely stationary.\n")
        else:
            f.write("\nConclusion: Series is likely non-stationary.\n")

def run_basic_eda(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    plot_rainfall_distribution(df)
    plot_monthly_average_rainfall(df)
    plot_time_series(df)

    plot_correlation_heatmap(df)
    plot_acf_graph(df)
    plot_pacf_graph(df)
    adf_stationarity_test(df)

    print("EDA completed.")