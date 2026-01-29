"""CNN backbones for perception."""

from typing import Literal

import torch
import torch.nn as nn
import torchvision.models as models


BackboneArch = Literal["resnet18", "mobilenetv3_large"]


class PerceptionBackbone(nn.Module):
    """Swappable CNN feature extractor for drone racing perception.

    Supports ResNet-18 and MobileNetV3-Large architectures, returning
    a fixed-size feature vector suitable for downstream tasks.
    """

    # Output feature dimensions for each architecture
    FEATURE_DIMS = {
        "resnet18": 512,
        "mobilenetv3_large": 1280,  # After projection layer
    }

    def __init__(
        self,
        arch: BackboneArch = "resnet18",
        pretrained: bool = True,
    ):
        """Initialize backbone.

        Args:
            arch: Architecture name ("resnet18" or "mobilenetv3_large")
            pretrained: Whether to load ImageNet pretrained weights
        """
        super().__init__()
        self.arch = arch
        self.feature_dim = self.FEATURE_DIMS[arch]

        if arch == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base_model = models.resnet18(weights=weights)
            # Remove the final FC layer, keep everything up to avgpool
            self.features = nn.Sequential(
                base_model.conv1,
                base_model.bn1,
                base_model.relu,
                base_model.maxpool,
                base_model.layer1,
                base_model.layer2,
                base_model.layer3,
                base_model.layer4,
                base_model.avgpool,
            )

        elif arch == "mobilenetv3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base_model = models.mobilenet_v3_large(weights=weights)
            # MobileNetV3: features (960) -> avgpool -> projection (1280)
            # classifier[0] is Linear(960, 1280) + Hardswish (pretrained)
            self.features = nn.Sequential(
                base_model.features,
                base_model.avgpool,
                nn.Flatten(1),
                base_model.classifier[0],  # Projection to 1280 with Hardswish
            )
            self._mobilenet_flatten_handled = True

        else:
            raise ValueError(f"Unknown architecture: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from input images.

        Args:
            x: Input tensor of shape [B, 3, H, W]

        Returns:
            Feature tensor of shape [B, feature_dim]
        """
        features = self.features(x)
        # MobileNetV3 already flattens in its Sequential
        if hasattr(self, "_mobilenet_flatten_handled"):
            return features
        return features.flatten(1)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward() for compatibility."""
        return self.forward(x)


class GateHead(nn.Module):
    """Head for gate centroid prediction.

    Predicts (cx, cy) normalized image coordinates of gate center.
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 128):
        """Initialize gate prediction head.

        Args:
            feature_dim: Input feature dimension from backbone
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),  # (cx, cy) normalized 0-1
            nn.Sigmoid(),  # Clamp to valid image coords
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict gate centroid from features.

        Args:
            features: Feature tensor of shape [B, feature_dim]

        Returns:
            Gate centroid tensor of shape [B, 2] (cx, cy in [0, 1])
        """
        return self.head(features)


class PerceptionHead(nn.Module):
    """Head for delta-pose prediction in Phase 1 pretraining.

    Predicts 6-DoF relative pose (tx, ty, tz, rx, ry, rz) from features.
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 256):
        """Initialize pose prediction head.

        Args:
            feature_dim: Input feature dimension from backbone
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 6),  # 6-DoF: tx, ty, tz, rx, ry, rz
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict delta pose from features.

        Args:
            features: Feature tensor of shape [B, feature_dim]

        Returns:
            Delta pose tensor of shape [B, 6]
        """
        return self.head(features)


class PerceptionModel(nn.Module):
    """Combined backbone + heads for Phase 1 perception pretraining.

    Supports multi-task learning with optional gate centroid prediction.
    """

    def __init__(
        self,
        arch: BackboneArch = "resnet18",
        pretrained: bool = True,
        hidden_dim: int = 256,
        enable_gate_head: bool = False,
    ):
        """Initialize perception model.

        Args:
            arch: Backbone architecture
            pretrained: Whether to use pretrained backbone
            hidden_dim: Hidden dimension for pose head
            enable_gate_head: Whether to add gate centroid prediction head
        """
        super().__init__()
        self.backbone = PerceptionBackbone(arch=arch, pretrained=pretrained)
        self.pose_head = PerceptionHead(
            feature_dim=self.backbone.feature_dim,
            hidden_dim=hidden_dim,
        )
        self.gate_head = GateHead(
            feature_dim=self.backbone.feature_dim,
        ) if enable_gate_head else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass: image -> predictions dict.

        Args:
            x: Input image tensor [B, 3, H, W]

        Returns:
            Dict with 'delta_pose' [B, 6] and optionally 'gate_centroid' [B, 2]
        """
        features = self.backbone(x)
        output = {"delta_pose": self.pose_head(features)}
        if self.gate_head is not None:
            output["gate_centroid"] = self.gate_head(features)
        return output

    def get_backbone(self) -> PerceptionBackbone:
        """Get the backbone for transfer to Phase 2."""
        return self.backbone


def get_backbone(
    arch: BackboneArch = "resnet18",
    pretrained: bool = True,
) -> PerceptionBackbone:
    """Factory function to create a backbone.

    Args:
        arch: Architecture name
        pretrained: Whether to use pretrained weights

    Returns:
        Initialized PerceptionBackbone
    """
    return PerceptionBackbone(arch=arch, pretrained=pretrained)
