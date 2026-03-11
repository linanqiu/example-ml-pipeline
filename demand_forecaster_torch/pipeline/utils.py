"""Utility functions for training reproducibility, logging, and metrics."""

import random
import logging

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_logging(log_file: str) -> None:
    """Configure logging to write to both file and console."""
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)


def compute_metrics(results: dict) -> dict:
    """Compute summary metrics from training results."""
    train_losses = results["history"]["train_loss"]
    val_losses = results["history"]["val_loss"]

    return {
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "best_val_loss": results["best_val_loss"],
        "total_epochs": results["final_epoch"],
        "train_val_gap": train_losses[-1] - val_losses[-1],
    }
