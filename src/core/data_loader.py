"""Handles loading data from multiple sources."""
import pandas as pd


def load_data(file_path):
    """
    Loads rainfall dataset from CSV file.
    """
    df = pd.read_csv(file_path)
    return df