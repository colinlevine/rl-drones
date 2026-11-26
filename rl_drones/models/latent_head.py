"""Latent context head for abstract scene understanding.

Projects pooled backbone features to a compact 128D latent representation
that captures high-level scene context for the RL policy.

Output: latent [B, 128]
Input: pooled features [B, 640]
"""

import torch
import torch.nn as nn


class LatentHead(nn.Module):
    """Latent context head for scene understanding.

    Projects pooled ConvNeXt features to a compact latent space that
    captures abstract information about the scene:
    - Gate visibility and approximate distance
    - Environmental context (track features, obstacles)
    - Motion cues from the visual stream

    This latent code complements the explicit corner/pose outputs by
    providing a learned, compressed representation for the policy.

    Architecture:
        pooled [B, 640]
            ↓
        Linear(640, 256) + GELU
            ↓
        Linear(256, 128) + LayerNorm
            ↓
        latent [B, 128]
    """

    def __init__(
        self,
        in_features: int = 640,
        hidden_features: int = 256,
        out_features: int = 128,
    ):
        """Initialize latent context head.

        Args:
            in_features: Input dimension (640 for ConvNeXt-Nano)
            hidden_features: Hidden layer dimension
            out_features: Output latent dimension (128 default)
        """
        super().__init__()

        self.latent_dim = out_features

        self.projection = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Linear(hidden_features, out_features),
        )

        # LayerNorm for stable training and policy input normalization
        self.norm = nn.LayerNorm(out_features)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """Project pooled features to latent space.

        Args:
            pooled: [B, 640] pooled features from backbone

        Returns:
            latent: [B, 128] latent context vector
        """
        latent = self.projection(pooled)
        latent = self.norm(latent)
        return latent

    def get_latent_dim(self) -> int:
        """Return the latent dimension."""
        return self.latent_dim
