"""EuRoC MAV dataset loader.

EuRoC MAV Dataset format:
    mav0/
    ├── cam0/
    │   └── data/           # PNG images named by timestamp (ns)
    │   └── data.csv        # timestamp, filename
    ├── imu0/
    │   └── data.csv        # timestamp, gx, gy, gz, ax, ay, az
    └── state_groundtruth_estimate0/
        └── data.csv        # timestamp, px, py, pz, qw, qx, qy, qz, vx, vy, vz, ...

Reference: https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets
"""

from pathlib import Path
from typing import Optional, Callable

import numpy as np
import pandas as pd
import torch

from .base import DroneDataset, DroneSample
from .calibration import CameraCalibration, load_euroc_calibration
from .sync import (
    find_nearest_timestamp,
    interpolate_poses,
    interpolate_imu,
    compute_delta_pose,
)


class EuRoCDataset(DroneDataset):
    """EuRoC MAV dataset for drone perception training.

    Loads synchronized image-pose pairs and computes delta poses
    for self-supervised pretraining.
    """

    def __init__(
        self,
        root: str | Path,
        sequences: list[str],
        transform: Optional[Callable] = None,
        sync_tolerance_ms: float = 10.0,
        skip_frames: int = 1,
        camera: str = "cam0",
        load_imu: bool = False,
        load_calibration: bool = False,
    ):
        """Initialize EuRoC dataset.

        Args:
            root: Root directory containing EuRoC sequences
            sequences: List of sequence names (e.g., ["MH_01_easy", "V1_01_easy"])
            transform: Optional image transform
            sync_tolerance_ms: Maximum time difference for sync (ms)
            skip_frames: Frames to skip between samples
            camera: Camera to use ("cam0" or "cam1")
            load_imu: Whether to load and interpolate IMU data
            load_calibration: Whether to load camera calibration from sensor.yaml
        """
        self.camera = camera
        self.load_imu = load_imu
        self.load_calibration_flag = load_calibration
        self.calibration: Optional[CameraCalibration] = None

        # Storage for sequence data (populated by _load_sequence)
        self._image_paths: list[Path] = []
        self._image_timestamps: list[int] = []
        self._positions: list[np.ndarray] = []
        self._quaternions: list[np.ndarray] = []
        self._imu_data: Optional[list[np.ndarray]] = [] if load_imu else None
        self._sequence_bounds: list[tuple[int, int]] = []

        super().__init__(
            root=root,
            sequences=sequences,
            transform=transform,
            sync_tolerance_ms=sync_tolerance_ms,
            skip_frames=skip_frames,
        )

    def _load_sequence(self, seq_path: Path, seq_name: str) -> None:
        """Load a single EuRoC sequence.

        Args:
            seq_path: Path to sequence directory (e.g., .../MH_01_easy)
            seq_name: Sequence name
        """
        mav_path = seq_path / "mav0"
        if not mav_path.exists():
            # Some extractions put data directly in seq folder
            mav_path = seq_path

        # Load calibration if requested (only once, from first sequence)
        if self.load_calibration_flag and self.calibration is None:
            try:
                self.calibration = load_euroc_calibration(seq_path, self.camera)
                print(f"Loaded calibration from {seq_name}: {self.calibration.resolution}")
            except FileNotFoundError as e:
                print(f"Warning: Could not load calibration for {seq_name}: {e}")

        # Load ground truth poses
        gt_path = mav_path / "state_groundtruth_estimate0" / "data.csv"
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground truth not found: {gt_path}")

        gt_df = pd.read_csv(gt_path)
        gt_df.columns = gt_df.columns.str.strip()  # Remove whitespace

        gt_timestamps = gt_df.iloc[:, 0].values.astype(np.int64)  # timestamp (ns)
        positions = gt_df.iloc[:, 1:4].values.astype(np.float32)  # px, py, pz
        # EuRoC uses qw, qx, qy, qz format
        quaternions = gt_df.iloc[:, 4:8].values.astype(np.float32)

        # Load image timestamps
        cam_path = mav_path / self.camera / "data.csv"
        if not cam_path.exists():
            raise FileNotFoundError(f"Camera data not found: {cam_path}")

        cam_df = pd.read_csv(cam_path)
        cam_df.columns = cam_df.columns.str.strip()
        image_timestamps = cam_df.iloc[:, 0].values.astype(np.int64)
        image_filenames = cam_df.iloc[:, 1].values

        # Load IMU if requested
        if self.load_imu:
            imu_path = mav_path / "imu0" / "data.csv"
            if imu_path.exists():
                imu_df = pd.read_csv(imu_path)
                imu_df.columns = imu_df.columns.str.strip()
                imu_timestamps = imu_df.iloc[:, 0].values.astype(np.int64)
                angular_vel = imu_df.iloc[:, 1:4].values.astype(np.float32)
                linear_accel = imu_df.iloc[:, 4:7].values.astype(np.float32)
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

        # Track sequence bounds for proper sample indexing
        start_idx = len(self._image_paths)

        # Add valid samples (where interpolation succeeded)
        image_dir = mav_path / self.camera / "data"
        for i, (ts, filename) in enumerate(zip(image_timestamps, image_filenames)):
            # Skip if outside interpolation range
            if np.all(interp_positions[i] == 0) and np.all(interp_quaternions[i] == 0):
                continue

            img_path = image_dir / filename.strip()
            if not img_path.exists():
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

        # Create sample indices (pairs of consecutive frames)
        for i in range(start_idx, end_idx - self.skip_frames):
            # Check if both frames are in the same sequence
            next_idx = i + self.skip_frames
            if next_idx < end_idx:
                self.samples.append({
                    "current_idx": i,
                    "next_idx": next_idx,
                    "sequence": seq_name,
                })

        print(f"Loaded {end_idx - start_idx} frames from {seq_name}, "
              f"{len(self.samples)} samples total")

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

        # Build sample (no gate labels for EuRoC)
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
