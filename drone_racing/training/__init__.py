"""Training modules for drone racing."""

from .phase1_perception import PerceptionTrainer, train_perception

__all__ = [
    "PerceptionTrainer",
    "train_perception",
]
