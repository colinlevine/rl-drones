"""Full drone racing model assembly for Phase 2/3.

This module is a stub - combines backbone, temporal, and fusion components.
"""

from typing import Optional

import torch
import torch.nn as nn

from .backbone import PerceptionBackbone, BackboneArch
from .temporal import CausalTransformerHead
from .fusion import StateFusionLayer, GoalConditioningLayer


class ControlHead(nn.Module):
    """Control output head for predicting drone actions.

    Outputs throttle, roll, pitch, yaw commands.
    """

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 256):
        """Initialize control head.

        Args:
            feature_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 4),  # throttle, roll, pitch, yaw
            nn.Tanh(),  # Normalize to [-1, 1]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict control commands.

        Args:
            features: Input features [B, feature_dim] or [B, T, feature_dim]

        Returns:
            Control commands [B, 4] or [B, T, 4]
        """
        return self.head(features)


class DroneRacingModel(nn.Module):
    """Complete drone racing model for Phase 2/3.

    Combines:
    - Visual backbone (frozen from Phase 1)
    - State fusion
    - Temporal transformer
    - Goal conditioning (Phase 3 only)
    - Control head

    This is a stub - full implementation in Phase 2.
    """

    def __init__(
        self,
        backbone_arch: BackboneArch = "resnet18",
        backbone_pretrained: bool = True,
        freeze_backbone: bool = True,
        state_dim: int = 13,
        use_temporal: bool = True,
        use_goal_conditioning: bool = False,
        transformer_layers: int = 4,
        transformer_heads: int = 8,
    ):
        """Initialize full racing model.

        Args:
            backbone_arch: CNN backbone architecture
            backbone_pretrained: Use pretrained backbone
            freeze_backbone: Whether to freeze backbone weights
            state_dim: Dimension of state vector
            use_temporal: Whether to use temporal transformer
            use_goal_conditioning: Whether to use goal conditioning (Phase 3)
            transformer_layers: Number of transformer layers
            transformer_heads: Number of attention heads
        """
        super().__init__()

        # Visual backbone
        self.backbone = PerceptionBackbone(
            arch=backbone_arch,
            pretrained=backbone_pretrained,
        )
        feature_dim = self.backbone.feature_dim

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # State fusion
        self.fusion = StateFusionLayer(
            visual_dim=feature_dim,
            state_dim=state_dim,
            output_dim=feature_dim,
        )

        # Temporal transformer (optional)
        self.use_temporal = use_temporal
        if use_temporal:
            self.temporal = CausalTransformerHead(
                feature_dim=feature_dim,
                num_heads=transformer_heads,
                num_layers=transformer_layers,
            )

        # Goal conditioning (optional, Phase 3)
        self.use_goal_conditioning = use_goal_conditioning
        if use_goal_conditioning:
            self.goal_conditioning = GoalConditioningLayer(feature_dim=feature_dim)

        # Control head
        self.control_head = ControlHead(feature_dim=feature_dim)

    def forward(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass for control prediction.

        Args:
            images: Input images [B, T, 3, H, W] or [B, 3, H, W]
            states: State vectors [B, T, state_dim] or [B, state_dim]
            goal: Optional goal vector [B, goal_dim] for Phase 3

        Returns:
            Control commands [B, T, 4] or [B, 4]
        """
        is_sequence = images.dim() == 5

        if is_sequence:
            B, T, C, H, W = images.shape
            # Process all frames through backbone
            images_flat = images.reshape(B * T, C, H, W)
            features_flat = self.backbone(images_flat)
            features = features_flat.reshape(B, T, -1)
        else:
            features = self.backbone(images)

        # Fuse with state
        fused = self.fusion(features, states)

        # Apply temporal transformer
        if self.use_temporal and is_sequence:
            fused = self.temporal(fused)

        # Apply goal conditioning
        if self.use_goal_conditioning and goal is not None:
            fused = self.goal_conditioning(fused, goal)

        # Predict control
        control = self.control_head(fused)

        return control

    def load_backbone_weights(self, checkpoint_path: str) -> None:
        """Load pretrained backbone weights from Phase 1.

        Args:
            checkpoint_path: Path to Phase 1 checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # Handle different checkpoint formats
        if "backbone_state_dict" in checkpoint:
            state_dict = checkpoint["backbone_state_dict"]
        elif "model_state_dict" in checkpoint:
            # Extract backbone weights from full model
            state_dict = {
                k.replace("backbone.", ""): v
                for k, v in checkpoint["model_state_dict"].items()
                if k.startswith("backbone.")
            }
        else:
            state_dict = checkpoint

        self.backbone.load_state_dict(state_dict)
        print(f"Loaded backbone weights from {checkpoint_path}")

    @torch.no_grad()
    def inference(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inference mode forward pass.

        Args:
            images: Input images
            states: State vectors
            goal: Optional goal vector

        Returns:
            Control commands
        """
        self.eval()
        return self.forward(images, states, goal)
