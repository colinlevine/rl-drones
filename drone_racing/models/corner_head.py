"""Corner detection head for gate keypoint localization.

Predicts 4 gate corners (8 coordinates) + 4 confidence scores using
spatial attention over ConvNeXt feature maps.

Output: corners [B, 4, 2] + confidences [B, 4]
Input: feature_maps [B, 640, 12, 12]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """Spatial attention module for keypoint localization.

    Uses soft-argmax to extract keypoint locations from heatmaps,
    enabling differentiable coordinate prediction.
    """

    def __init__(self, spatial_size: int = 12, temperature: float = 1.0):
        """Initialize spatial attention.

        Args:
            spatial_size: Size of feature map (12 for 384x384 input with ConvNeXt)
            temperature: Softmax temperature (lower = sharper peaks)
        """
        super().__init__()
        self.spatial_size = spatial_size
        self.temperature = temperature

        # Create coordinate grids using CENTER-PIXEL coordinates
        # Each grid cell (i,j) maps to the center of that cell: (i+0.5)/size
        # This correctly accounts for 32x downsampling from 384x384 input
        coords = (torch.arange(spatial_size, dtype=torch.float32) + 0.5) / spatial_size
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", grid_x.flatten())
        self.register_buffer("grid_y", grid_y.flatten())

    def forward(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Extract coordinates via soft-argmax.

        Args:
            heatmap: [B, K, H, W] heatmaps for K keypoints

        Returns:
            coords: [B, K, 2] (x, y) coordinates in [0, 1]
        """
        B, K, H, W = heatmap.shape

        # Flatten spatial dims
        heatmap_flat = heatmap.view(B, K, -1)  # [B, K, H*W]

        # Soft-argmax with temperature
        weights = F.softmax(heatmap_flat / self.temperature, dim=-1)

        # Compute expected coordinates
        x = (weights * self.grid_x).sum(dim=-1)  # [B, K]
        y = (weights * self.grid_y).sum(dim=-1)  # [B, K]

        coords = torch.stack([x, y], dim=-1)  # [B, K, 2]
        return coords


class CornerHead(nn.Module):
    """Corner detection head for gate keypoint prediction.

    Architecture:
        feature_maps [B, 640, 12, 12]
            ↓
        Conv layers (channel reduction + spatial processing)
            ↓
        Heatmap branch → [B, 4, 12, 12] → soft-argmax → corners [B, 4, 2]
        Confidence branch → [B, 4] per-corner confidences

    The 4 corners are ordered: top-left, top-right, bottom-right, bottom-left.
    """

    def __init__(
        self,
        in_channels: int = 640,
        hidden_channels: int = 256,
        spatial_size: int = 12,
        num_corners: int = 4,
        temperature: float = 0.5,
    ):
        """Initialize corner detection head.

        Args:
            in_channels: Input feature channels (640 for ConvNeXt-Nano)
            hidden_channels: Hidden layer channels
            spatial_size: Feature map spatial size
            num_corners: Number of corners to detect (4 for gates)
            temperature: Soft-argmax temperature
        """
        super().__init__()

        self.num_corners = num_corners
        self.spatial_size = spatial_size

        # Shared feature processing
        self.conv_shared = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(32, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(32, hidden_channels),
            nn.GELU(),
        )

        # Heatmap prediction (one channel per corner)
        self.conv_heatmap = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 2, num_corners, 1),
        )

        # Confidence prediction (from pooled features)
        self.conf_pool = nn.AdaptiveAvgPool2d(1)
        self.conf_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Linear(hidden_channels // 2, num_corners),
            nn.Sigmoid(),
        )

        # Soft-argmax for differentiable coordinate extraction
        self.spatial_attention = SpatialAttention(
            spatial_size=spatial_size,
            temperature=temperature,
        )

    def forward(
        self, feature_maps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict corner locations and confidences.

        Args:
            feature_maps: [B, 640, 12, 12] from ConvNeXt backbone

        Returns:
            Tuple of:
                - corners: [B, 4, 2] corner coordinates in [0, 1]
                - confidences: [B, 4] per-corner confidence scores
                - heatmaps: [B, 4, 12, 12] raw heatmaps (for visualization/loss)
        """
        # Shared processing
        shared = self.conv_shared(feature_maps)  # [B, 256, 12, 12]

        # Heatmap branch
        heatmaps = self.conv_heatmap(shared)  # [B, 4, 12, 12]

        # Extract coordinates via soft-argmax
        corners = self.spatial_attention(heatmaps)  # [B, 4, 2]

        # Confidence branch
        pooled = self.conf_pool(shared).flatten(1)  # [B, 256]
        confidences = self.conf_head(pooled)  # [B, 4]

        return corners, confidences, heatmaps

    def get_corners_with_confidence(
        self, feature_maps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get corners and confidences (no heatmaps, for inference).

        Args:
            feature_maps: [B, 640, 12, 12] from ConvNeXt backbone

        Returns:
            Tuple of:
                - corners: [B, 4, 2] corner coordinates
                - confidences: [B, 4] per-corner confidence scores
        """
        corners, confidences, _ = self.forward(feature_maps)
        return corners, confidences
