"""Model architectures for drone racing.

V1 (Legacy):
    - PerceptionBackbone: ResNet-18 backbone with PoseHead and GateHead
    - PerceptionModel: Complete V1 model for 2080D stacked features

V2 (Modern Hybrid):
    - ConvNeXtNanoBackbone: ConvNeXt-Nano for better spatial reasoning
    - CornerHead: Full corner detection (4 keypoints)
    - LatentHead: Abstract scene context (128D)
    - EProPnP: Differentiable 6-DoF pose estimation
    - PerceptionModelV2: Complete V2 model for 150D hybrid state
"""

# V1 exports (legacy compatibility)
from .backbone import PerceptionBackbone, PerceptionModel, get_backbone

# V2 exports (modern hybrid architecture)
from .convnext_backbone import ConvNeXtNanoBackbone, get_convnext_backbone
from .corner_head import CornerHead, SpatialAttention
from .latent_head import LatentHead
from .epro_pnp import EProPnP, GATE_CORNERS_3D, GATE_WIDTH, GATE_HEIGHT
from .perception_v2 import PerceptionModelV2, HYBRID_STATE_DIM

__all__ = [
    # V1 (legacy)
    "PerceptionBackbone",
    "PerceptionModel",
    "get_backbone",
    # V2 (modern)
    "ConvNeXtNanoBackbone",
    "get_convnext_backbone",
    "CornerHead",
    "SpatialAttention",
    "LatentHead",
    "EProPnP",
    "GATE_CORNERS_3D",
    "GATE_WIDTH",
    "GATE_HEIGHT",
    "PerceptionModelV2",
    "HYBRID_STATE_DIM",
]
