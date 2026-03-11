"""Entry point for demand forecasting model training.

Loads configuration, prepares data, initializes model and trainer,
and runs the training loop.
"""

import os
import logging

import torch
import yaml

from utils import *
from data_loader import create_dataloaders
from model import DemandLSTM
from trainer import Trainer


def load_config(config_path: str) -> dict:
    """Load training configuration from a YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    config = load_config(config_path)

    log_path = os.path.join(os.path.dirname(__file__), "..", "last_run.log")
    setup_logging(log_path)
    logger = logging.getLogger(__name__)

    set_seed(config["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Build data loaders
    data_cfg = config["data"]
    data_path = os.path.join(os.path.dirname(__file__), "..", data_cfg["input_path"])

    train_loader, test_loader = create_dataloaders(
        data_path=data_path,
        feature_columns=data_cfg["feature_columns"],
        target_column=data_cfg["target_column"],
        window_size=data_cfg["window_size"],
        batch_size=config["training"]["batch_size"],
        test_size=config["training"]["test_size"],
        seed=config["training"]["seed"],
    )

    # Create model
    n_features = len(data_cfg["feature_columns"])
    model = DemandLSTM(
        input_size=n_features,
        hidden_sizes=config["model"]["hidden_sizes"],
        dropout=config["model"]["dropout"],
    )
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    checkpoint_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        learning_rate=config["training"]["learning_rate"],
        checkpoint_dir=checkpoint_dir,
        device=str(device),
    )

    results = trainer.train(num_epochs=config["training"]["num_epochs"])

    # Report final metrics
    final_metrics = compute_metrics(results)
    logger.info(f"Final train loss: {results['history']['train_loss'][-1]:.4f}")
    logger.info(f"Final val loss: {results['history']['val_loss'][-1]:.4f}")
    logger.info(f"Best val loss: {results['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()
