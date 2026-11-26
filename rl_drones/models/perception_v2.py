"""Unified V2 Perception Model combining all new components.

Architecture:
    Image [B, 3, 384, 384]
        ↓
    ConvNeXt-Nano Backbone → feature_maps [B, 640, 12, 12] + pooled [B, 640]
        ↓
    ┌───────────────────────────┬─────────────────────────┐
    │     Corner Head           │      Latent Head        │
    │  corners [B, 4, 2]        │   latent [B, 128]       │
    │  confidences [B, 4]       │                         │
    └───────────┬───────────────┴─────────────────────────┘
                ↓
    EPro-PnP → pose [B, 6] + covariance [B, 6]
                ↓
    Hybrid State Vector (~150D)

Hybrid state composition:
    - gate_pose: [6] tx, ty, tz, rx, ry, rz
    - covariance: [6] uncertainty per pose component
    - corner_conf: [4] per-corner confidence
    - velocity: [6] estimated from pose history (populated by obs builder)
    - latent_context: [128] abstract scene features
    Total: 6 + 6 + 4 + 6 + 128 = 150D
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .convnext_backbone import ConvNeXtNanoBackbone
from .corner_head import CornerHead
from .latent_head import LatentHead
from .epro_pnp import EProPnP


# Hybrid state dimensions
POSE_DIM = 6
COVARIANCE_DIM = 6
CORNER_CONF_DIM = 4
VELOCITY_DIM = 6
LATENT_DIM = 128
HYBRID_STATE_DIM = POSE_DIM + COVARIANCE_DIM + CORNER_CONF_DIM + VELOCITY_DIM + LATENT_DIM  # 150


class PerceptionModelV2(nn.Module):
    """V2 Perception Model for autonomous drone racing.

    Combines ConvNeXt-Nano backbone with corner detection, EPro-PnP pose
    estimation, and latent context extraction for a modern hybrid architecture.

    Key improvements over V1 (ResNet-18 + centroid):
    - Full corner detection (4 keypoints vs 1 centroid)
    - Differentiable 6-DoF pose estimation via EPro-PnP
    - Compact 150D hybrid state (vs 2080D stacked features)
    - Better spatial reasoning with 7x7 kernels
    - Uncertainty-aware pose estimates

    Attributes:
        backbone: ConvNeXt-Nano feature extractor
        corner_head: Corner detection and confidence
        latent_head: Latent context projection
        epro_pnp: Differentiable PnP for pose estimation
    """

    def __init__(
        self,
        pretrained: bool = True,
        image_size: int = 384,
        latent_dim: int = LATENT_DIM,
        focal_length: float = 500.0,
    ):
        """Initialize V2 Perception Model.

        Args:
            pretrained: Use ImageNet pretrained backbone
            image_size: Input image size (384 recommended)
            latent_dim: Latent context dimension (128 default)
            focal_length: Camera focal length for PnP (pixels)
        """
        super().__init__()

        self.image_size = image_size
        self.latent_dim = latent_dim

        # ConvNeXt-Nano backbone
        self.backbone = ConvNeXtNanoBackbone(
            pretrained=pretrained,
            image_size=image_size,
        )

        # Corner detection head
        self.corner_head = CornerHead(
            in_channels=640,
            spatial_size=image_size // 32,
        )

        # Latent context head
        self.latent_head = LatentHead(
            in_features=640,
            out_features=latent_dim,
        )

        # EPro-PnP for pose estimation
        self.epro_pnp = EProPnP(
            image_size=image_size,
            focal_length=focal_length,
        )

    def forward(
        self, images: torch.Tensor, K: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Full forward pass with all outputs.

        Args:
            images: [B, 3, 384, 384] input images
            K: [B, 3, 3] camera intrinsics (optional)

        Returns:
            Dict with:
                - corners: [B, 4, 2] corner coordinates
                - corner_conf: [B, 4] corner confidences
                - heatmaps: [B, 4, 12, 12] corner heatmaps
                - pose: [B, 6] 6-DoF pose estimate
                - covariance: [B, 6] pose uncertainty
                - latent: [B, 128] latent context
                - feature_maps: [B, 640, 12, 12] backbone features
        """
        # Extract backbone features
        feature_maps, pooled = self.backbone(images)

        # Corner detection
        corners, corner_conf, heatmaps = self.corner_head(feature_maps)

        # EPro-PnP pose estimation
        pose, covariance = self.epro_pnp(corners, corner_conf, K)

        # Latent context
        latent = self.latent_head(pooled)

        return {
            "corners": corners,
            "corner_conf": corner_conf,
            "heatmaps": heatmaps,
            "pose": pose,
            "covariance": covariance,
            "latent": latent,
            "feature_maps": feature_maps,
        }

    def get_hybrid_state(
        self,
        images: torch.Tensor,
        velocity: Optional[torch.Tensor] = None,
        K: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get hybrid state vector for RL policy.

        Args:
            images: [B, 3, 384, 384] input images
            velocity: [B, 6] velocity estimate (zeros if not available)
            K: [B, 3, 3] camera intrinsics (optional)

        Returns:
            state: [B, 150] hybrid state vector
        """
        B = images.shape[0]
        device = images.device

        # Get all outputs
        outputs = self.forward(images, K)

        # Use zero velocity if not provided
        if velocity is None:
            velocity = torch.zeros(B, VELOCITY_DIM, device=device)

        # Assemble hybrid state
        # [pose(6) | covariance(6) | corner_conf(4) | velocity(6) | latent(128)]
        state = torch.cat([
            outputs["pose"],           # [B, 6]
            outputs["covariance"],     # [B, 6]
            outputs["corner_conf"],    # [B, 4]
            velocity,                  # [B, 6]
            outputs["latent"],         # [B, 128]
        ], dim=1)

        return state

    @torch.no_grad()
    def inference(
        self,
        images: torch.Tensor,
        velocity: Optional[torch.Tensor] = None,
        K: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inference-only forward pass returning hybrid state.

        Args:
            images: [B, 3, 384, 384] input images
            velocity: [B, 6] velocity estimate
            K: [B, 3, 3] camera intrinsics

        Returns:
            state: [B, 150] hybrid state vector
        """
        self.eval()
        return self.get_hybrid_state(images, velocity, K)

    def get_corners_and_pose(
        self, images: torch.Tensor, K: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get corners and pose for visualization/debugging.

        Args:
            images: [B, 3, 384, 384] input images
            K: [B, 3, 3] camera intrinsics

        Returns:
            Tuple of:
                - corners: [B, 4, 2]
                - corner_conf: [B, 4]
                - pose: [B, 6]
                - covariance: [B, 6]
        """
        outputs = self.forward(images, K)
        return (
            outputs["corners"],
            outputs["corner_conf"],
            outputs["pose"],
            outputs["covariance"],
        )

    @staticmethod
    def get_hybrid_state_dim() -> int:
        """Return the hybrid state dimension (150)."""
        return HYBRID_STATE_DIM

    @staticmethod
    def get_state_components() -> Dict[str, Tuple[int, int]]:
        """Return state component indices for slicing.

        Returns:
            Dict mapping component name to (start, end) indices
        """
        idx = 0
        components = {}

        components["pose"] = (idx, idx + POSE_DIM)
        idx += POSE_DIM

        components["covariance"] = (idx, idx + COVARIANCE_DIM)
        idx += COVARIANCE_DIM

        components["corner_conf"] = (idx, idx + CORNER_CONF_DIM)
        idx += CORNER_CONF_DIM

        components["velocity"] = (idx, idx + VELOCITY_DIM)
        idx += VELOCITY_DIM

        components["latent"] = (idx, idx + LATENT_DIM)
        idx += LATENT_DIM

        return components
