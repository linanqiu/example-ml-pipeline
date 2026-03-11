"""Data loading and preprocessing for demand forecasting.

Handles CSV ingestion, feature engineering (rolling averages),
sliding window construction, and train/test DataLoader creation.
"""

import os
import logging

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class DemandDataset(Dataset):
    """PyTorch dataset wrapping sliding windows of demand features."""

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling average features for quantity sold."""
    df = df.sort_values("date").copy()
    df["quantity_rolling_7d"] = (
        df.groupby("product_id")["quantity_sold"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    df["quantity_rolling_30d"] = (
        df.groupby("product_id")["quantity_sold"]
        .transform(lambda x: x.rolling(30, min_periods=1).mean())
    )
    df["price_rolling_7d"] = (
        df.groupby("product_id")["price"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    return df


def create_sliding_windows(
    data: np.ndarray, target: np.ndarray, window_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding windows over the feature matrix.

    Each window contains `window_size` consecutive timesteps of features,
    paired with the target value at the end of the window.
    """
    windows = []
    targets = []
    for i in range(len(data) - window_size):
        windows.append(data[i : i + window_size])
        targets.append(target[i + window_size])

    features = np.array(windows)
    labels = np.array(targets)
    return features, labels


def load_and_prepare(
    data_path: str,
    feature_columns: list[str],
    target_column: str,
    window_size: int = 30,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CSV data and return preprocessed sliding windows.

    Reads the full dataset, engineers rolling features, normalizes,
    creates sliding windows, and splits into train/test sets.
    """
    df = pd.read_csv(data_path, parse_dates=["date"])
    logger.info(f"Loaded {len(df)} rows from {data_path}")

    df = add_rolling_features(df)
    df = df.dropna(subset=feature_columns + [target_column])

    feature_data = df[feature_columns].values.astype(np.float64)
    target_data = df[target_column].values.astype(np.float64)

    # Normalize features for stable training
    scaler = StandardScaler()
    feature_data = scaler.fit_transform(feature_data)

    features, labels = create_sliding_windows(feature_data, target_data, window_size)
    logger.info(f"Created {len(features)} windows of size {window_size}")

    # Split into train and test sets
    train_idx, test_idx = train_test_split(
        range(len(features)), test_size=test_size, shuffle=True, random_state=seed
    )

    X_train = features[train_idx]
    y_train = labels[train_idx]
    X_test = features[test_idx]
    y_test = labels[test_idx]

    return X_train, y_train, X_test, y_test


def create_dataloaders(
    data_path: str,
    feature_columns: list[str],
    target_column: str,
    window_size: int = 30,
    batch_size: int = 64,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build train and test DataLoaders from a CSV file.

    Returns a tuple of (train_loader, test_loader).
    """
    X_train, y_train, X_test, y_test = load_and_prepare(
        data_path, feature_columns, target_column,
        window_size=window_size, test_size=test_size, seed=seed,
    )

    train_dataset = DemandDataset(X_train, y_train)
    test_dataset = DemandDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, num_workers=0
    )

    logger.info(
        f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}"
    )
    return train_loader, test_loader
