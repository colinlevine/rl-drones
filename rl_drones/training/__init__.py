"""Training modules for drone racing.

V1 (Legacy):
    - PerceptionTrainer: ResNet-18 + centroid training
    - train_perception: V1 training entry point

V2 (Modern Hybrid):
    - Training logic is in notebooks/03_train_phase1.ipynb
    - Uses PerceptionModelV2 with 4-corner detection + EPro-PnP
"""

from .phase1_perception import PerceptionTrainer, train_perception

__all__ = [
    # V1 (legacy)
    "PerceptionTrainer",
    "train_perception",
]
