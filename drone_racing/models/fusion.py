"""State vector fusion layer for combining visual and state information.

This module is a stub for Phase 2/3 implementation.
"""

import torch
import torch.nn as nn


class StateFusionLayer(nn.Module):
    """Fuses visual features with drone state vector.

    Combines CNN features with state information (IMU, velocity, etc.)
    for control prediction in Phase 2/3.

    This is a stub - full implementation in Phase 2.
    """

    def __init__(
        self,
        visual_dim: int = 512,
        state_dim: int = 13,  # Default: 3 pos + 4 quat + 3 vel + 3 angular_vel
        output_dim: int = 512,
        hidden_dim: int = 256,
    ):
        """Initialize fusion layer.

        Args:
            visual_dim: Dimension of visual features from backbone
            state_dim: Dimension of state vector
            output_dim: Output dimension after fusion
            hidden_dim: Hidden dimension for state encoding
        """
        super().__init__()
        self.visual_dim = visual_dim
        self.state_dim = state_dim
        self.output_dim = output_dim

        # Encode state vector to match visual feature dimension
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, visual_dim),
            nn.ReLU(inplace=True),
        )

        # Fusion layer (concatenate + project)
        self.fusion = nn.Sequential(
            nn.Linear(visual_dim * 2, output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim, output_dim),
        )

        # Layer norm for stability
        self.norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        visual_features: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse visual features with state vector.

        Args:
            visual_features: Visual features [B, visual_dim] or [B, T, visual_dim]
            state: State vector [B, state_dim] or [B, T, state_dim]

        Returns:
            Fused features [B, output_dim] or [B, T, output_dim]
        """
        # Handle both 2D and 3D inputs
        is_sequence = visual_features.dim() == 3

        if is_sequence:
            B, T, _ = visual_features.shape
            # Reshape for batch processing
            visual_flat = visual_features.reshape(B * T, -1)
            state_flat = state.reshape(B * T, -1)
        else:
            visual_flat = visual_features
            state_flat = state

        # Encode state
        state_encoded = self.state_encoder(state_flat)

        # Concatenate and fuse
        concat = torch.cat([visual_flat, state_encoded], dim=-1)
        fused = self.fusion(concat)
        output = self.norm(fused)

        if is_sequence:
            output = output.reshape(B, T, -1)

        return output


class GoalConditioningLayer(nn.Module):
    """Adds goal conditioning for Phase 3 racing.

    Encodes relative gate position and orientation for goal-driven control.

    This is a stub - full implementation in Phase 3.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        goal_dim: int = 7,  # 3 relative pos + 4 relative quat
    ):
        """Initialize goal conditioning.

        Args:
            feature_dim: Dimension of input features
            goal_dim: Dimension of goal vector
        """
        super().__init__()
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, feature_dim),
        )

        # FiLM-style conditioning (scale and shift)
        self.scale = nn.Linear(feature_dim, feature_dim)
        self.shift = nn.Linear(feature_dim, feature_dim)

    def forward(
        self,
        features: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """Apply goal conditioning to features.

        Args:
            features: Input features [B, feature_dim] or [B, T, feature_dim]
            goal: Goal vector [B, goal_dim] or [B, T, goal_dim]

        Returns:
            Conditioned features with same shape as input
        """
        goal_encoded = self.goal_encoder(goal)
        scale = self.scale(goal_encoded)
        shift = self.shift(goal_encoded)

        # FiLM: y = scale * x + shift
        return features * (1 + scale) + shift
