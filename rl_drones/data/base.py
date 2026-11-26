"""Abstract base classes for drone racing datasets."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


@dataclass
class DroneSample:
    """A single sample from a drone dataset.

    Contains an image pair and the delta pose between them for
    self-supervised perception pretraining.
    """

    # Current frame image (transformed)
    image: torch.Tensor  # [3, H, W]

    # Delta pose from current to next frame (6-DoF)
    # Format: [tx, ty, tz, rx, ry, rz] in meters and radians
    delta_pose: torch.Tensor  # [6]

    # Timestamp in nanoseconds (for debugging/analysis)
    timestamp: int

    # Optional: next frame image for consistency losses
    next_image: Optional[torch.Tensor] = None  # [3, H, W]

    # Optional: full pose (for evaluation)
    pose: Optional[torch.Tensor] = None  # [7] - xyz + quaternion

    # Optional: IMU data interpolated to image timestamp
    imu: Optional[torch.Tensor] = None  # [6] - angular_vel + linear_accel

    # Optional: gate centroid in normalized image coords (for multi-task learning)
    gate_centroid: Optional[torch.Tensor] = None  # [2] - (cx, cy) in [0, 1]
    gate_visible: bool = False  # Whether a gate is visible in the frame

    # Optional: gate corners for V2 architecture (full corner detection)
    gate_corners: Optional[torch.Tensor] = None  # [4, 2] - tl, tr, br, bl in [0, 1]
    corner_visibility: Optional[torch.Tensor] = None  # [4] - per-corner visibility flags


class DroneDataset(Dataset, ABC):
    """Abstract base class for drone racing datasets.

    Provides common interface for EuRoC, UZH-FPV, and other datasets.
    Subclasses must implement _load_sequence() and _get_sample().
    """

    def __init__(
        self,
        root: str | Path,
        sequences: list[str],
        transform: Optional[Callable] = None,
        sync_tolerance_ms: float = 10.0,
        skip_frames: int = 1,
    ):
        """Initialize dataset.

        Args:
            root: Root directory containing dataset sequences
            sequences: List of sequence names to load
            transform: Optional transform to apply to images
            sync_tolerance_ms: Maximum time difference for synchronization (ms)
            skip_frames: Number of frames to skip between samples
        """
        self.root = Path(root).expanduser()
        self.sequences = sequences
        self.transform = transform
        self.sync_tolerance_ns = int(sync_tolerance_ms * 1e6)  # Convert to ns
        self.skip_frames = skip_frames

        # Storage for loaded data
        self.samples: list[dict] = []

        # Load all sequences
        for seq_name in sequences:
            seq_path = self.root / seq_name
            if not seq_path.exists():
                raise FileNotFoundError(f"Sequence not found: {seq_path}")
            self._load_sequence(seq_path, seq_name)

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples loaded from {sequences}")

    @abstractmethod
    def _load_sequence(self, seq_path: Path, seq_name: str) -> None:
        """Load a single sequence into self.samples.

        Args:
            seq_path: Path to sequence directory
            seq_name: Name of the sequence
        """
        pass

    @abstractmethod
    def _get_sample(self, idx: int) -> DroneSample:
        """Get a single sample by index.

        Args:
            idx: Sample index

        Returns:
            DroneSample with image and delta pose
        """
        pass

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> DroneSample:
        """Get a sample by index."""
        return self._get_sample(idx)

    def _load_image(self, path: Path) -> Image.Image:
        """Load an image from disk.

        Args:
            path: Path to image file

        Returns:
            PIL Image in RGB format
        """
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img

    def _apply_transform(self, image: Image.Image) -> torch.Tensor:
        """Apply transform to image.

        Args:
            image: PIL Image

        Returns:
            Transformed tensor
        """
        if self.transform is not None:
            return self.transform(image)
        # Default: convert to tensor and normalize
        img_array = np.array(image, dtype=np.float32) / 255.0
        return torch.from_numpy(img_array).permute(2, 0, 1)


def collate_drone_samples(samples: list[DroneSample]) -> dict[str, torch.Tensor]:
    """Collate function for DataLoader.

    Args:
        samples: List of DroneSample instances

    Returns:
        Dictionary with batched tensors
    """
    batch = {
        "image": torch.stack([s.image for s in samples]),
        "delta_pose": torch.stack([s.delta_pose for s in samples]),
        "timestamp": torch.tensor([s.timestamp for s in samples], dtype=torch.int64),
    }

    # Handle optional fields (only include if ALL samples have the field)
    if all(s.next_image is not None for s in samples):
        batch["next_image"] = torch.stack([s.next_image for s in samples])

    if all(s.pose is not None for s in samples):
        batch["pose"] = torch.stack([s.pose for s in samples])

    if all(s.imu is not None for s in samples):
        batch["imu"] = torch.stack([s.imu for s in samples])

    # Gate detection fields (for multi-task learning)
    batch["gate_visible"] = torch.tensor([s.gate_visible for s in samples])
    # Stack gate centroids, using zeros for samples without visible gates
    gate_centroids = []
    for s in samples:
        if s.gate_centroid is not None:
            gate_centroids.append(s.gate_centroid)
        else:
            gate_centroids.append(torch.zeros(2))
    batch["gate_centroid"] = torch.stack(gate_centroids)

    # V2: Gate corners and per-corner visibility (for corner detection head)
    gate_corners = []
    corner_visibility = []
    for s in samples:
        if s.gate_corners is not None:
            gate_corners.append(s.gate_corners)
        else:
            gate_corners.append(torch.zeros(4, 2))
        if s.corner_visibility is not None:
            corner_visibility.append(s.corner_visibility)
        else:
            corner_visibility.append(torch.zeros(4))
    batch["gate_corners"] = torch.stack(gate_corners)
    batch["corner_visibility"] = torch.stack(corner_visibility)

    return batch
