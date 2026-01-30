"""TII Racing behavioral cloning dataset for RL warm-start.

Loads piloted flight data with control channels for imitation learning.
Uses frozen PerceptionModelV2 to extract 150D observations from images.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class TIIBehavioralCloningDataset(Dataset):
    """Dataset for behavioral cloning from TII piloted flights.

    Extracts (observation, action) pairs for imitation learning.
    Observations are extracted via frozen PerceptionModelV2.
    Actions are normalized control channels from human pilots.

    Control Channel Normalization (PWM 1000-2000 → RL [-1, 1]):
        - Thrust: INVERTED! -(ch - 1500) / 500  (2000=up → -1, 1000=down → +1)
        - Yaw:    (ch - 1500) / 500  (>1500=right → +1)
        - Pitch:  (ch - 1500) / 500  (>1500=back → +1)
        - Roll:   (ch - 1500) / 500  (>1500=right → +1)

    Action vector order (matching RL env): [thrust, yaw, pitch, roll]
    """

    def __init__(
        self,
        root: str | Path,
        transform: Optional[Callable] = None,
        subsample_rate: int = 1,
        piloted_only: bool = True,
    ):
        """Initialize BC dataset.

        Args:
            root: Root directory containing TII Racing data
            transform: Optional transform for images (should match perception model)
            subsample_rate: Use every Nth sample (for faster prototyping)
            piloted_only: Only use piloted flights (recommended for BC)
        """
        self.root = Path(root).expanduser()
        self.transform = transform
        self.subsample_rate = subsample_rate
        self.piloted_only = piloted_only

        # Storage for samples: list of (image_path, action) tuples
        self.samples: list[tuple[Path, np.ndarray]] = []

        # Discover and load sequences
        self._load_sequences()

    def _load_sequences(self) -> None:
        """Discover and load all valid piloted sequences."""
        data_dir = self.root / "data"
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        # Determine which subdirectories to scan
        subdirs = ["piloted"] if self.piloted_only else ["piloted", "autonomous"]

        for subdir in subdirs:
            subdir_path = data_dir / subdir
            if not subdir_path.exists():
                continue

            for flight_dir in sorted(subdir_path.iterdir()):
                if not flight_dir.is_dir():
                    continue
                if not flight_dir.name.startswith("flight-"):
                    continue

                try:
                    self._load_flight(flight_dir)
                except Exception as e:
                    print(f"Warning: Failed to load {flight_dir}: {e}")

        if not self.samples:
            raise RuntimeError(
                f"No samples found in {self.root}. "
                "Ensure piloted flights exist with *_cam_ts_sync.csv files."
            )

        print(f"Loaded {len(self.samples)} BC samples from {len(subdirs)} subdirs")

    def _load_flight(self, flight_dir: Path) -> None:
        """Load a single flight sequence.

        Args:
            flight_dir: Path to flight directory
        """
        # Find camera-synced CSV
        csv_files = list(flight_dir.glob("*_cam_ts_sync.csv"))
        if not csv_files:
            return
        csv_path = csv_files[0]

        # Find camera directory
        camera_dirs = list(flight_dir.glob("camera_flight-*"))
        if not camera_dirs:
            return
        camera_dir = camera_dirs[0]

        # Load CSV
        df = pd.read_csv(csv_path)

        # Check for required columns
        required_cols = [
            "img_filename",
            "channels_thrust",
            "channels_yaw",
            "channels_pitch",
            "channels_roll",
        ]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing column {col} in {csv_path}")

        # Process each row
        for idx in range(0, len(df), self.subsample_rate):
            row = df.iloc[idx]

            # Get image path
            img_filename = row["img_filename"]
            img_path = camera_dir / img_filename
            if not img_path.exists():
                # Try with frame_ prefix
                frame_idx = idx
                img_path = camera_dir / f"frame_{frame_idx}.jpg"
                if not img_path.exists():
                    continue

            # Extract and normalize control channels
            action = self._normalize_controls(
                thrust=row["channels_thrust"],
                yaw=row["channels_yaw"],
                pitch=row["channels_pitch"],
                roll=row["channels_roll"],
            )

            self.samples.append((img_path, action))

    def _normalize_controls(
        self,
        thrust: float,
        yaw: float,
        pitch: float,
        roll: float,
    ) -> np.ndarray:
        """Normalize PWM controls (1000-2000) to RL range ([-1, 1]).

        CRITICAL: Thrust is INVERTED between TII and RL conventions!
        - TII: 2000=up, 1000=down
        - RL:  -1=up, +1=down

        Args:
            thrust: PWM thrust value (1000-2000)
            yaw: PWM yaw value (1000-2000)
            pitch: PWM pitch value (1000-2000)
            roll: PWM roll value (1000-2000)

        Returns:
            action: [4] normalized action vector [thrust, yaw, pitch, roll]
        """
        # Thrust: INVERTED! 2000 (up in TII) → -1 (up in RL)
        thrust_rl = -(thrust - 1500) / 500

        # Yaw, Pitch, Roll: Standard normalization
        yaw_rl = (yaw - 1500) / 500
        pitch_rl = (pitch - 1500) / 500
        roll_rl = (roll - 1500) / 500

        # Clip to [-1, 1] (handles any out-of-range PWM values)
        action = np.array([thrust_rl, yaw_rl, pitch_rl, roll_rl], dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        return action

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single (image, action) pair.

        Args:
            idx: Sample index

        Returns:
            Tuple of (image [3, H, W], action [4])
        """
        img_path, action = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transform (should resize and normalize for perception model)
        if self.transform is not None:
            image = self.transform(image)
        else:
            # Default: convert to tensor
            image = torch.from_numpy(np.array(image)).float() / 255.0
            image = image.permute(2, 0, 1)  # [H, W, C] → [C, H, W]

        action_tensor = torch.tensor(action, dtype=torch.float32)

        return image, action_tensor

    def get_flight_splits(
        self, train_ratio: float = 0.8
    ) -> tuple[list[int], list[int]]:
        """Get train/val split indices that don't mix frames from same flight.

        Args:
            train_ratio: Fraction of samples for training

        Returns:
            Tuple of (train_indices, val_indices)
        """
        # Group samples by flight directory
        flight_groups: dict[str, list[int]] = {}
        for idx, (img_path, _) in enumerate(self.samples):
            flight_name = img_path.parent.parent.name
            if flight_name not in flight_groups:
                flight_groups[flight_name] = []
            flight_groups[flight_name].append(idx)

        # Split flights (not individual samples)
        flight_names = list(flight_groups.keys())
        n_train_flights = int(len(flight_names) * train_ratio)

        train_flights = flight_names[:n_train_flights]
        val_flights = flight_names[n_train_flights:]

        train_indices = []
        val_indices = []

        for flight in train_flights:
            train_indices.extend(flight_groups[flight])
        for flight in val_flights:
            val_indices.extend(flight_groups[flight])

        return train_indices, val_indices


def get_bc_transforms(image_size: int = 384):
    """Get transforms for BC dataset matching PerceptionModelV2.

    Args:
        image_size: Target image size (384 for V2)

    Returns:
        Transform function
    """
    from torchvision import transforms

    # ImageNet normalization (matching perception model)
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def denormalize_controls(
    thrust_rl: float,
    yaw_rl: float,
    pitch_rl: float,
    roll_rl: float,
) -> tuple[float, float, float, float]:
    """Convert RL actions ([-1, 1]) back to PWM (1000-2000).

    CRITICAL: Thrust is INVERTED!
    - RL: -1=up, +1=down
    - TII: 2000=up, 1000=down

    Args:
        thrust_rl: Normalized thrust (-1 to 1)
        yaw_rl: Normalized yaw (-1 to 1)
        pitch_rl: Normalized pitch (-1 to 1)
        roll_rl: Normalized roll (-1 to 1)

    Returns:
        Tuple of (thrust_pwm, yaw_pwm, pitch_pwm, roll_pwm)
    """
    thrust_pwm = 1500 - (thrust_rl * 500)  # INVERTED
    yaw_pwm = 1500 + (yaw_rl * 500)
    pitch_pwm = 1500 + (pitch_rl * 500)
    roll_pwm = 1500 + (roll_rl * 500)

    return thrust_pwm, yaw_pwm, pitch_pwm, roll_pwm
