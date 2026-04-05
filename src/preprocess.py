import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from src.data_loader import load_dataset


def preprocess_data(filepath='data/stock_data.csv', feature_cols=None):
    """
    Load dataset, optionally use multiple features, scale with MinMaxScaler.
    Returns scaled_data (numpy), scaler, and the raw DataFrame.
    """
    df = load_dataset(filepath)

    if feature_cols is None:
        feature_cols = ['Close']

    # Keep only available columns
    available = [c for c in feature_cols if c in df.columns]
    if not available:
        raise ValueError(f"None of {feature_cols} found in dataset columns: {df.columns.tolist()}")

    data = df[available].values  # shape: (n, num_features)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    return scaled_data, scaler, df
