"""Script to train and evaluate a classifier of any modality."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import TrainingConfig
from src.models.factory import build_optimizer
from src.training.early_stopping import EarlyStopping


def set_seed(seed: int) -> None:
    """Fixes all the random generators.

    Args:
        seed: Seed.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    """Class to train a classifier with early stopping on the validation loss."""

    def __init__(self, model: nn.Module, training_config: TrainingConfig) -> None:
        """Constructor of the class.

        Args:
            model: Model to train.
            training_config: Configuration for the training.
        """

        self.device = training_config.device
        self.epochs = training_config.epochs
        self.model = model.to(self.device)
        self.optimizer = build_optimizer(model, training_config)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, self.epochs
        )
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=training_config.label_smoothing
        )
        self.early_stopping = EarlyStopping(
            training_config.patience, training_config.delta
        )
        self.use_amp = self.device == "cuda"
        self.scaler = torch.amp.GradScaler(self.device, enabled=self.use_amp)
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float]:
        """Goes through a loader once.

        Args:
            loader: Data loader.
            train: Whether to update the weights.

        Returns:
            Mean loss and accuracy over the clips.
        """

        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            with (
                torch.set_grad_enabled(train),
                torch.autocast(self.device, enabled=self.use_amp),
            ):
                logits = self.model(inputs)
                loss = self.criterion(logits, targets)
            if train:
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            total_loss += loss.item() * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum())
            total += len(targets)
        return total_loss / total, correct / total

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader, weights_path: Path
    ) -> nn.Module:
        """Trains the model.

        Args:
            train_loader: Train loader.
            val_loader: Validation loader.
            weights_path: Path where the best weights are saved.

        Returns:
            Model with the best validation loss.
        """

        weights_path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(self.epochs):
            for split, loader in (("train", train_loader), ("val", val_loader)):
                loss, accuracy = self._run_epoch(loader, train=split == "train")
                self.history[f"{split}_loss"].append(loss)
                self.history[f"{split}_acc"].append(accuracy)
            self.scheduler.step()
            self.early_stopping(
                self.history["val_loss"][-1], self.model.state_dict(), str(weights_path)
            )
            if self.early_stopping.apply_early_stop:
                break

        load_weights(self.model, weights_path, self.device)
        return self.model


def load_weights(model: nn.Module, weights_path: Path, device: str) -> None:
    """Loads saved weights into a model.

    Args:
        model: Model with the same architecture.
        weights_path: Path of the weights.
        device: Device where the weights are placed.
    """

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Predicts the class of every clip.

    Args:
        model: Trained model.
        loader: Loader without shuffling.
        device: Device of the model.

    Returns:
        Targets and predictions. Dimensions: [N] each.
    """

    model.eval()
    targets, predictions = [], []
    for inputs, labels in loader:
        predictions.append(model(inputs.to(device)).argmax(dim=1).cpu())
        targets.append(labels)
    return torch.cat(targets).numpy(), torch.cat(predictions).numpy()
