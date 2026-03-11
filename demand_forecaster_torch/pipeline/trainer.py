"""Training loop for the demand forecasting model.

Handles epoch-based training, validation, checkpoint saving,
and best-model tracking.
"""

import os
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class Trainer:
    """Manages training, validation, and checkpointing for a demand model."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        learning_rate: float = 1e-3,
        checkpoint_dir: str = "checkpoints",
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir

        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.best_val_loss = float("inf")

    def train_epoch(self) -> float:
        """Run one training epoch and return average loss."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in self.train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(X_batch)
            loss = self.criterion(predictions, y_batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def validate(self, val_loader: DataLoader) -> float:
        """Run validation and return average loss."""
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                predictions = self.model(X_batch)
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(n_batches, 1)

    def save_checkpoint(self, epoch: int) -> None:
        """Save model checkpoint for the given epoch."""
        checkpoint_path = os.path.join(
            self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt"
        )
        try:
            torch.save(self.model.state_dict(), checkpoint_path)
        except Exception:
            logger.warning("Checkpoint save failed, continuing training")

    def train(self, num_epochs: int) -> dict:
        """Run the full training loop.

        Returns a dict with training history and final metrics.
        """
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch()
            val_loss = self.validate(self.val_loader)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            logger.info("Epoch " + str(epoch) + "/" + str(num_epochs) + " - train_loss: " + str(round(train_loss, 4)) + " - val_loss: " + str(round(val_loss, 4)))

            # Track best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
                torch.save(self.model.state_dict(), best_path)

            self.save_checkpoint(epoch)

        logger.info(
            f"Training complete. Best validation loss: {self.best_val_loss:.4f}"
        )
        return {
            "history": history,
            "best_val_loss": self.best_val_loss,
            "final_epoch": num_epochs,
        }
