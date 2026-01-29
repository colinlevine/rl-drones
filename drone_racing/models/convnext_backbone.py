"""ConvNeXt-Nano backbone for V2 architecture.

Uses timm's ConvNeXt-Nano implementation with 5M parameters and 7x7 kernels
for better global shape perception compared to ResNet-18.

Output: Feature maps [B, 640, 12, 12] and pooled features [B, 640]
Input: 384x384 images (larger than V1's 224x224 for better corner detection)
"""

from typing import Tuple

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    raise ImportError("timm required for ConvNeXt backbone. Install with: pip install timm>=0.9.0")


class ConvNeXtNanoBackbone(nn.Module):
    """ConvNeXt-Nano backbone for drone racing perception.

    Advantages over ResNet-18:
    - 7x7 kernels capture larger spatial context (better for gate detection)
    - Modern architecture with better accuracy/compute tradeoff
    - LayerNorm instead of BatchNorm (more stable training)
    - Larger receptive field helps with corner localization

    Outputs:
        feature_maps: [B, 640, 12, 12] - spatial features for corner head
        pooled: [B, 640] - global features for latent head
    """

    def __init__(
        self,
        pretrained: bool = True,
        image_size: int = 384,
        drop_rate: float = 0.0,
    ):
        """Initialize ConvNeXt-Nano backbone.

        Args:
            pretrained: Use ImageNet pretrained weights
            image_size: Input image size (384 recommended for corner detection)
            drop_rate: Dropout rate for classifier (not used, kept for compatibility)
        """
        super().__init__()

        self.image_size = image_size
        self.feature_dim = 640  # ConvNeXt-Nano output channels

        # Load ConvNeXt-Nano from timm
        self.backbone = timm.create_model(
            "convnext_nano",
            pretrained=pretrained,
            features_only=True,  # Return feature maps, not classification
            out_indices=[3],  # Only final stage (stride 32)
        )

        # Calculate output spatial size
        # For 384x384 input with stride 32: 384/32 = 12
        self.spatial_size = image_size // 32

        # Global average pooling for latent head
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features from input images.

        Args:
            x: Input tensor [B, 3, H, W] (expects H=W=384)

        Returns:
            Tuple of:
                - feature_maps: [B, 640, 12, 12] spatial features
                - pooled: [B, 640] global features
        """
        # Get feature maps from backbone
        features = self.backbone(x)
        feature_maps = features[0]  # [B, 640, 12, 12]

        # Global pooling for latent context
        pooled = self.global_pool(feature_maps)  # [B, 640, 1, 1]
        pooled = pooled.flatten(1)  # [B, 640]

        return feature_maps, pooled

    def get_feature_maps_only(self, x: torch.Tensor) -> torch.Tensor:
        """Get only spatial feature maps (for corner head).

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            feature_maps: [B, 640, 12, 12]
        """
        features = self.backbone(x)
        return features[0]

    def get_pooled_only(self, x: torch.Tensor) -> torch.Tensor:
        """Get only pooled features (for latent head).

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            pooled: [B, 640]
        """
        feature_maps, pooled = self.forward(x)
        return pooled


def get_convnext_backbone(
    pretrained: bool = True,
    image_size: int = 384,
) -> ConvNeXtNanoBackbone:
    """Factory function for ConvNeXt-Nano backbone.

    Args:
        pretrained: Use ImageNet pretrained weights
        image_size: Input image size

    Returns:
        Configured ConvNeXtNanoBackbone instance
    """
    return ConvNeXtNanoBackbone(
        pretrained=pretrained,
        image_size=image_size,
    )
