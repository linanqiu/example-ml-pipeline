"""Utility functions for the demand forecasting pipeline."""

import logging
import random

import numpy as np


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def setup_logging(log_file):
    """Configure logging to file and console.

    Args:
        log_file: Path to log output file.
    """
    fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root_logger.addHandler(console_handler)


def compute_metrics(y_true, y_pred):
    """Compute basic regression metrics.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        Dictionary with RMSE and MAE.
    """
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    return {"rmse": rmse, "mae": mae}


def format_feature_importance(importances_df, top_n=10):
    """Log top feature importances in a readable format.

    Args:
        importances_df: DataFrame with 'feature' and 'importance' columns.
        top_n: Number of top features to display.
    """
    logger = logging.getLogger(__name__)
    logger.info("=== Top %d Feature Importances ===", top_n)
    for i, row in importances_df.head(top_n).iterrows():
        logger.info(
            "  %2d. %-25s %.4f", i + 1, row["feature"] + ":", row["importance"]
        )
