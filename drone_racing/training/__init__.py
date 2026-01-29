"""Training modules for drone racing.

V1 (Legacy):
    - PerceptionTrainer: ResNet-18 + centroid training
    - train_perception: V1 training entry point

V2 (Modern Hybrid):
    - PerceptionTrainerV2: ConvNeXt-Nano + corners + EPro-PnP training
    - train_perception_v2: V2 training entry point
    - V2TrainingConfig: V2 training configuration
"""

from .phase1_perception import PerceptionTrainer, train_perception
from .phase1_perception_v2 import (
    PerceptionTrainerV2,
    train_perception_v2,
    V2TrainingConfig,
)

__all__ = [
    # V1 (legacy)
    "PerceptionTrainer",
    "train_perception",
    # V2 (modern)
    "PerceptionTrainerV2",
    "train_perception_v2",
    "V2TrainingConfig",
]
