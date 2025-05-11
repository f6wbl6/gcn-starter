# models/base_model.py
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import settings
from logger import set_logger

logger = set_logger()


class BaseModel(nn.Module, ABC):
    def __init__(self):
        super(BaseModel, self).__init__()

    @abstractmethod
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass of the model. Must be implemented by subclasses.
        """
        pass

    @abstractmethod
    def train_step(
        self, data: Data, optimizer: optim.Optimizer, criterion: nn.Module
    ) -> float:
        """
        Performs a single training step. Must be implemented by subclasses.
        """
        pass

    @abstractmethod
    def validate(self, data: Data, criterion: nn.Module) -> float:
        """
        Performs validation on a single data instance. Must be implemented by subclasses.
        """
        pass

    @abstractmethod
    def predict(self, data: Data) -> torch.Tensor:
        """
        Generates predictions for a single data instance. Must be implemented by subclasses.
        """
        pass

    @abstractmethod
    def get_embeddings(self, data: Data) -> torch.Tensor:
        """
        Extracts node embeddings. Must be implemented by subclasses.
        """
        pass

    def fit(
        self,
        data_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        epochs: int = 100,
        patience: int = 10,
        # Use settings for default paths, but allow override
        checkpoint_path: Optional[str] = None,
        mlflow_log_path: Optional[str] = None,
    ):
        """
        Trains the model with early stopping and checkpoint saving using a DataLoader.
        Adapted for link prediction tasks (focus on loss metrics).

        Args:
            data_loader (torch_geometric.loader.DataLoader): The DataLoader for training data.
                                                             Should yield batches suitable for link prediction.
            optimizer (torch.optim.Optimizer): The optimizer to use.
            criterion (torch.nn.Module): The loss function to use (or None if loss is internal to train_step/validate).
            epochs (int): The number of epochs to train for.
            patience (int): The number of epochs to wait before early stopping based on validation loss.
            checkpoint_path (str, optional): The path to save the best model checkpoint.
                                            Defaults to path constructed from settings.
            mlflow_log_path (str, optional): The path to save the MLflow-compatible CSV log.
                                             Defaults to path constructed from settings.
        """
        # Construct default paths if not provided
        if checkpoint_path is None:
            checkpoint_path = str(settings.checkpoint_dir / "checkpoint.pth")
        if mlflow_log_path is None:
            mlflow_log_path = str(settings.log_dir / "mlflow_log.csv")

        # Ensure directories exist (config.py already does this, but good practice here too)
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        Path(mlflow_log_path).parent.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        epochs_without_improvement = 0
        best_model_state = None

        # Prepare MLflow-compatible CSV log (updated headers for link prediction)
        with open(mlflow_log_path, "w") as f:
            f.write("epoch,train_loss,val_loss\n")  # Removed test_acc

        for epoch in range(epochs):
            # Train step
            train_loss = self._train_epoch(data_loader, optimizer, criterion)

            # Validation
            val_loss = self._validate_epoch(data_loader, criterion)

            # Log metrics to CSV
            with open(mlflow_log_path, "a") as f:
                f.write(f"{epoch},{train_loss},{val_loss}\n")  # Removed test_acc

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                best_model_state = self.state_dict()
                torch.save(best_model_state, checkpoint_path)
                logger.info(
                    f"Epoch {epoch}: Validation loss improved to {best_val_loss:.4f}. Saving checkpoint."
                )
            else:
                epochs_without_improvement += 1
                logger.info(
                    f"Epoch {epoch}: Validation loss did not improve. Patience: {epochs_without_improvement}/{patience}"
                )
                if epochs_without_improvement > patience:
                    logger.info("Early stopping triggered")
                    break

        # Load best model
        if best_model_state is not None:
            self.load_state_dict(best_model_state)
            logger.info(f"Loaded best model from {checkpoint_path}")
        else:
            logger.info("No improvement during training, using initial model")

    def _train_epoch(
        self, data_loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module
    ) -> float:
        """
        Performs one training epoch for link prediction.

        Args:
            data_loader (torch_geometric.loader.DataLoader): DataLoader yielding link prediction batches.
            optimizer (torch.optim.Optimizer): The optimizer.
            criterion (torch.nn.Module): The loss function (or None if internal).

        Returns:
            float: Average training loss for the epoch.
        """
        self.train()
        total_loss = 0
        num_batches = 0
        for data in data_loader:  # data here is the batch from DataLoader
            # train_step should handle the specific batch structure for link prediction
            loss = self.train_step(data, optimizer, criterion)
            total_loss += loss
            num_batches += 1
        # Avoid division by zero if data_loader is empty
        return total_loss / num_batches if num_batches > 0 else 0.0

    def _validate_epoch(self, data_loader: DataLoader, criterion: nn.Module) -> float:
        """
        Performs one validation epoch for link prediction.

        Args:
            data_loader (torch_geometric.loader.DataLoader): DataLoader yielding link prediction batches.
            criterion (torch.nn.Module): The loss function (or None if internal).

        Returns:
            float: Average validation loss for the epoch.
        """
        self.eval()
        total_loss = 0
        num_batches = 0
        with torch.no_grad():
            for data in data_loader:  # data here is the batch from DataLoader
                # validate should handle the specific batch structure for link prediction
                loss = self.validate(data, criterion)
                total_loss += loss
                num_batches += 1
        # Avoid division by zero if data_loader is empty
        return total_loss / num_batches if num_batches > 0 else float("inf")

    # _test_epoch for node classification accuracy is removed as BaseModel is now
    # focused on link prediction tasks. Subclasses can implement task-specific
    # evaluation methods if needed.
    # def _test_epoch(...)
