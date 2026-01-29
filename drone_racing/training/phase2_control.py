"""Phase 2: Behavioral cloning for control prediction.

This module is a stub for future implementation.

Phase 2 will:
- Load frozen backbone from Phase 1
- Add temporal transformer head
- Train on DCL game logs: (image_seq, state) -> action
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.full_model import DroneRacingModel


class ControlTrainer:
    """Trainer for Phase 2 behavioral cloning.

    STUB - To be implemented when DCL game logs are available.
    """

    def __init__(
        self,
        model: DroneRacingModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 5e-5,
        device: str = "cuda",
    ):
        """Initialize control trainer.

        Args:
            model: DroneRacingModel with frozen backbone
            train_loader: Training data loader
            val_loader: Optional validation loader
            learning_rate: Learning rate for trainable parameters
            device: Device to train on
        """
        self.model = model.to(device)
        self.device = device

        # Only train non-frozen parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)

        raise NotImplementedError(
            "Phase 2 training is not yet implemented. "
            "Waiting for DCL game log format specification."
        )

    def train(self, num_epochs: int) -> None:
        """Train control model.

        Args:
            num_epochs: Number of epochs to train
        """
        raise NotImplementedError("Phase 2 training not implemented")


def train_control(config: dict) -> ControlTrainer:
    """Train control model from config.

    STUB - To be implemented.

    Args:
        config: Configuration dictionary

    Returns:
        Trained ControlTrainer instance
    """
    raise NotImplementedError(
        "Phase 2 training requires DCL game log dataset. "
        "Expected format: (image_sequence, state_vector) -> action"
    )
