"""UZH-FPV dataset loader.

UZH-FPV Dataset format:
    sequence_name/
    ├── img/                # PNG images named by timestamp (ns)
    ├── groundtruth.txt     # TUM format: timestamp tx ty tz qx qy qz qw
    └── imu.txt             # timestamp, angular_velocity (3), linear_acceleration (3)

Reference: https://fpv.ifi.uzh.ch/
"""

from pathlib import Path
from typing import Optional, Callable

import numpy as np
import torch

from .base import DroneDataset, DroneSample
from .calibration import CameraCalibration, load_uzh_fpv_calibration
from .sync import (
    interpolate_poses,
    interpolate_imu,
    compute_delta_pose,
)


class UZHFPVDataset(DroneDataset):
    """UZH-FPV dataset for drone perception training.

    Loads synchronized image-pose pairs from the UZH FPV drone racing dataset.
    """

    def __init__(
        self,
        root: str | Path,
        sequences: list[str] | None = None,
        transform: Optional[Callable] = None,
        sync_tolerance_ms: float = 10.0,
        skip_frames: int = 1,
        subsample_rate: int = 1,
        load_imu: bool = False,
        load_calibration: bool = False,
    ):
        """Initialize UZH-FPV dataset.

        Args:
            root: Root directory containing UZH-FPV sequences
            sequences: List of sequence names (e.g., ["indoor_forward_3"]).
                       If None or empty, auto-discovers all valid sequences.
            transform: Optional image transform
            sync_tolerance_ms: Maximum time difference for sync (ms)
            skip_frames: Frames to skip between samples
            subsample_rate: Use every Nth frame pair (for faster prototyping)
            load_imu: Whether to load and interpolate IMU data
            load_calibration: Whether to load camera calibration from calib.txt
        """
        self.load_imu = load_imu
        self.load_calibration_flag = load_calibration
        self.subsample_rate = subsample_rate
        self.calibration: Optional[CameraCalibration] = None

        # Storage for sequence data
        self._image_paths: list[Path] = []
        self._image_timestamps: list[int] = []
        self._positions: list[np.ndarray] = []
        self._quaternions: list[np.ndarray] = []
        self._imu_data: Optional[list[np.ndarray]] = [] if load_imu else None
        self._sequence_bounds: list[tuple[int, int]] = []

        root = Path(root).expanduser()

        # Auto-discover sequences if not specified or empty
        if not sequences:
            sequences = self._discover_sequences(root)

        if not sequences:
            raise RuntimeError(f"No sequences found in {root}")

        super().__init__(
            root=root,
            sequences=sequences,
            transform=transform,
            sync_tolerance_ms=sync_tolerance_ms,
            skip_frames=skip_frames,
        )

    def _discover_sequences(self, root: Path) -> list[str]:
        """Discover all valid UZH-FPV sequences in root directory.

        A valid sequence has groundtruth.txt and left_images.txt.

        Args:
            root: Root directory to search

        Returns:
            List of sequence directory names
        """
        sequences = []
        for seq_dir in sorted(root.iterdir()):
            if not seq_dir.is_dir():
                continue

            # Check for required files
            has_gt = (seq_dir / "groundtruth.txt").exists() or \
                     (seq_dir / "stamped_groundtruth.txt").exists()
            has_images = (seq_dir / "left_images.txt").exists()

            if has_gt and has_images:
                sequences.append(seq_dir.name)

        return sequences

    def _load_sequence(self, seq_path: Path, seq_name: str) -> None:
        """Load a single UZH-FPV sequence.

        Args:
            seq_path: Path to sequence directory
            seq_name: Sequence name
        """
        # Load calibration if requested (only once, from first sequence)
        if self.load_calibration_flag and self.calibration is None:
            try:
                self.calibration = load_uzh_fpv_calibration(seq_path)
                print(f"Loaded calibration from {seq_name}: {self.calibration.resolution}")
            except FileNotFoundError as e:
                print(f"Warning: Could not load calibration for {seq_name}: {e}")

        # Load ground truth (TUM format)
        gt_path = seq_path / "groundtruth.txt"
        if not gt_path.exists():
            # Try alternative naming
            gt_path = seq_path / "stamped_groundtruth.txt"
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground truth not found in {seq_path}")

        gt_data = self._load_tum_trajectory(gt_path)
        gt_timestamps = gt_data[:, 0].astype(np.int64)
        positions = gt_data[:, 1:4].astype(np.float32)
        # TUM format: qx qy qz qw -> convert to qw qx qy qz
        quaternions_tum = gt_data[:, 4:8].astype(np.float32)
        quaternions = quaternions_tum[:, [3, 0, 1, 2]]  # Reorder to wxyz

        # Find images and their timestamps from left_images.txt
        # UZH-FPV format: # id timestamp image_name
        images_file = seq_path / "left_images.txt"
        if not images_file.exists():
            raise FileNotFoundError(f"left_images.txt not found in {seq_path}")

        image_timestamps = []
        valid_image_files = []
        with open(images_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    # Format: id timestamp image_path
                    timestamp = float(parts[1])
                    # Convert to nanoseconds if in seconds
                    if timestamp < 1e12:
                        timestamp *= 1e9
                    image_path = seq_path / parts[2]
                    if image_path.exists():
                        image_timestamps.append(int(timestamp))
                        valid_image_files.append(image_path)

        image_timestamps = np.array(image_timestamps, dtype=np.int64)

        # Load IMU if requested
        if self.load_imu:
            imu_path = seq_path / "imu.txt"
            if imu_path.exists():
                imu_data = self._load_imu_file(imu_path)
                imu_timestamps = imu_data[:, 0].astype(np.int64)
                angular_vel = imu_data[:, 1:4].astype(np.float32)
                linear_accel = imu_data[:, 4:7].astype(np.float32)
            else:
                print(f"Warning: IMU data not found for {seq_name}")
                imu_timestamps = None

        # Interpolate poses to image timestamps
        interp_positions, interp_quaternions = interpolate_poses(
            image_timestamps, gt_timestamps, positions, quaternions
        )

        # Interpolate IMU if loaded
        if self.load_imu and imu_timestamps is not None:
            interp_gyro, interp_accel = interpolate_imu(
                image_timestamps, imu_timestamps, angular_vel, linear_accel
            )

        # Track sequence bounds
        start_idx = len(self._image_paths)

        # Add valid samples
        for i, (ts, img_path) in enumerate(zip(image_timestamps, valid_image_files)):
            # Skip if outside interpolation range
            if np.all(interp_positions[i] == 0) and np.all(interp_quaternions[i] == 0):
                continue

            self._image_paths.append(img_path)
            self._image_timestamps.append(int(ts))
            self._positions.append(interp_positions[i])
            self._quaternions.append(interp_quaternions[i])

            if self.load_imu:
                imu_combined = np.concatenate([interp_gyro[i], interp_accel[i]])
                self._imu_data.append(imu_combined)

        end_idx = len(self._image_paths)
        self._sequence_bounds.append((start_idx, end_idx))

        # Create sample indices with subsampling
        for i in range(start_idx, end_idx - self.skip_frames, self.subsample_rate):
            next_idx = i + self.skip_frames
            if next_idx < end_idx:
                self.samples.append({
                    "current_idx": i,
                    "next_idx": next_idx,
                    "sequence": seq_name,
                })

        print(f"Loaded {end_idx - start_idx} frames from {seq_name}, "
              f"{len(self.samples)} samples total")

    def _load_tum_trajectory(self, path: Path) -> np.ndarray:
        """Load trajectory file in TUM format.

        TUM format: timestamp tx ty tz qx qy qz qw
        Handles comments (lines starting with #) and variable whitespace.

        Args:
            path: Path to trajectory file

        Returns:
            Array of shape [N, 8] with trajectory data
        """
        data = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 8:
                    # timestamp tx ty tz qx qy qz qw
                    timestamp = float(parts[0])
                    # Convert to nanoseconds if in seconds
                    if timestamp < 1e12:  # Likely in seconds
                        timestamp *= 1e9
                    row = [timestamp] + [float(x) for x in parts[1:8]]
                    data.append(row)

        return np.array(data, dtype=np.float64)

    def _load_imu_file(self, path: Path) -> np.ndarray:
        """Load IMU data file.

        Format: timestamp gx gy gz ax ay az

        Args:
            path: Path to IMU file

        Returns:
            Array of shape [N, 7] with IMU data
        """
        data = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 7:
                    timestamp = float(parts[0])
                    if timestamp < 1e12:
                        timestamp *= 1e9
                    row = [timestamp] + [float(x) for x in parts[1:7]]
                    data.append(row)

        return np.array(data, dtype=np.float64)

    def _get_sample(self, idx: int) -> DroneSample:
        """Get a single sample by index.

        Args:
            idx: Sample index

        Returns:
            DroneSample with image and delta pose
        """
        sample_info = self.samples[idx]
        curr_idx = sample_info["current_idx"]
        next_idx = sample_info["next_idx"]

        # Load current image
        image = self._load_image(self._image_paths[curr_idx])

        # Apply transform
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = self._apply_transform(image)

        # Compute delta pose
        delta_pose = compute_delta_pose(
            self._positions[curr_idx],
            self._quaternions[curr_idx],
            self._positions[next_idx],
            self._quaternions[next_idx],
        )

        # Build sample (no gate labels for UZH-FPV)
        sample = DroneSample(
            image=image_tensor,
            delta_pose=torch.from_numpy(delta_pose),
            timestamp=self._image_timestamps[curr_idx],
            pose=torch.from_numpy(np.concatenate([
                self._positions[curr_idx],
                self._quaternions[curr_idx],
            ])),
            gate_centroid=None,
            gate_visible=False,
        )

        # Add IMU if available
        if self._imu_data is not None:
            sample.imu = torch.from_numpy(self._imu_data[curr_idx])

        return sample

    def get_sequence_info(self) -> dict:
        """Get information about loaded sequences.

        Returns:
            Dictionary with sequence statistics
        """
        info = {
            "total_frames": len(self._image_paths),
            "total_samples": len(self.samples),
            "sequences": {},
        }

        for (start, end), seq_name in zip(
            self._sequence_bounds, self.sequences
        ):
            info["sequences"][seq_name] = {
                "frames": end - start,
                "samples": sum(
                    1 for s in self.samples if s["sequence"] == seq_name
                ),
            }

        return info
