"""Data loading and preparation utilities for demand forecasting."""

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def load_data(config):
    """Load demand data from parquet file.

    Args:
        config: Configuration dictionary with data.input_path.

    Returns:
        DataFrame with weekly demand data.
    """
    input_path = config["data"]["input_path"]
    logger.info("Reading data from %s", input_path)
    df = pd.read_parquet(input_path)
    df = df.copy()

    logger.info(
        "Loaded %s rows | %s unique SKUs | Date range: %s to %s",
        f"{len(df):,}",
        f"{df['sku_id'].nunique():,}",
        df["week_date"].min(),
        df["week_date"].max(),
    )
    return df


def prepare_train_test(df, feature_cols, target_col, config):
    """Prepare features and split into train/test sets.

    Applies standard scaling to numerical features and splits data
    into training and test partitions.

    Args:
        df: DataFrame with engineered features.
        feature_cols: List of feature column names.
        target_col: Target column name.
        config: Configuration dictionary.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) as numpy arrays.
    """
    X = df[feature_cols].values
    y = df[target_col].values

    numerical_mask = [
        i
        for i, col in enumerate(feature_cols)
        if col in config["data"]["numerical_features"]
    ]

    scaler = StandardScaler()
    X[:, numerical_mask] = scaler.fit_transform(X[:, numerical_mask])
    logger.info(
        "Applied StandardScaler to %d numerical features", len(numerical_mask)
    )

    test_size = config["training"]["test_size"]
    seed = config["training"]["seed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, shuffle=True
    )
    logger.info(
        "Train/test split: %s/%s (%s/%s, shuffle=True)",
        f"{len(X_train):,}",
        f"{len(X_test):,}",
        f"{1 - test_size:.0%}",
        f"{test_size:.0%}",
    )

    return X_train, X_test, y_train, y_test
