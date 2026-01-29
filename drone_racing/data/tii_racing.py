"""TII Racing drone dataset loader.

Loads images, poses, and gate centroid labels from the TII Racing dataset.
https://github.com/tii-racing/drone-racing-dataset
"""

from pathlib import Path
from typing import Optional, Callable

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from .base import DroneDataset, DroneSample
from .calibration import CameraCalibration, load_tii_racing_calibration


class TIIRacingDataset(DroneDataset):
    """TII Racing drone dataset with gate labels.

    Data format:
    - Images: data/{piloted,autonomous}/flight-*/camera_flight-*/frame_*.jpg
    - Poses: data/{piloted,autonomous}/flight-*/*_cam_ts_sync.csv
    - Labels: data/{piloted,autonomous}/flight-*/label_flight-*/frame_*.txt (YOLO format)

    The CSV contains columns:
    - timestamp: Camera timestamp
    - drone_x, drone_y, drone_z: Position in meters
    - drone_roll, drone_pitch, drone_yaw: Orientation in radians

    YOLO label format: class cx cy w h ... (normalized coords)
    """

    def __init__(
        self,
        root: str | Path,
        sequences: list[str] | None = None,
        transform: Optional[Callable] = None,
        sync_tolerance_ms: float = 10.0,
        skip_frames: int = 1,
        subsample_rate: int = 1,
        load_gate_labels: bool = True,
        load_calibration: bool = False,
    ):
        """Initialize TII Racing dataset.

        Args:
            root: Root directory containing TII Racing data
            sequences: List of flight names (e.g., ["flight-1", "flight-2"]).
                       If None, auto-discovers all flights.
            transform: Optional transform to apply to images
            sync_tolerance_ms: Maximum time difference for synchronization (ms)
            skip_frames: Number of frames to skip between samples
            subsample_rate: Use every Nth frame pair (for faster prototyping)
            load_gate_labels: Whether to load gate centroid labels
            load_calibration: Whether to load camera calibration
        """
        self.subsample_rate = subsample_rate
        self.load_gate_labels = load_gate_labels
        self.calibration: Optional[CameraCalibration] = None

        # Storage for sequence data
        self._poses: dict[str, np.ndarray] = {}
        self._timestamps: dict[str, np.ndarray] = {}
        self._image_paths: dict[str, list[Path]] = {}
        self._label_paths: dict[str, list[Path | None]] = {}

        root = Path(root).expanduser()

        # Load calibration if requested
        if load_calibration:
            try:
                self.calibration = load_tii_racing_calibration(root)
                print(f"Loaded TII-Racing calibration: {self.calibration.resolution}")
            except FileNotFoundError as e:
                print(f"Warning: Could not load TII-Racing calibration: {e}")

        # Auto-discover sequences if not specified
        if sequences is None:
            sequences = self._discover_sequences(root)

        if not sequences:
            raise RuntimeError(f"No sequences found in {root}")

        # Call parent init (will call _load_sequence for each)
        super().__init__(
            root=root,
            sequences=sequences,
            transform=transform,
            sync_tolerance_ms=sync_tolerance_ms,
            skip_frames=skip_frames,
        )

    def _discover_sequences(self, root: Path) -> list[str]:
        """Discover all valid flight sequences.

        Args:
            root: Root directory

        Returns:
            List of flight sequence names
        """
        sequences = []

        # Check both piloted and autonomous subdirectories
        for subdir in ["piloted", "autonomous"]:
            data_dir = root / "data" / subdir
            if not data_dir.exists():
                continue

            for flight_dir in sorted(data_dir.iterdir()):
                if not flight_dir.is_dir():
                    continue
                if not flight_dir.name.startswith("flight-"):
                    continue

                # Check for required files
                csv_files = list(flight_dir.glob("*_cam_ts_sync.csv"))
                camera_dirs = list(flight_dir.glob("camera_flight-*"))

                if csv_files and camera_dirs:
                    # Store relative path from root
                    rel_path = f"data/{subdir}/{flight_dir.name}"
                    sequences.append(rel_path)

        return sequences

    def _load_sequence(self, seq_path: Path, seq_name: str) -> None:
        """Load a single flight sequence.

        Args:
            seq_path: Path to flight directory
            seq_name: Name of the sequence
        """
        # Find the camera-synced CSV
        csv_files = list(seq_path.glob("*_cam_ts_sync.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No *_cam_ts_sync.csv found in {seq_path}")
        csv_path = csv_files[0]

        # Find camera directory
        camera_dirs = list(seq_path.glob("camera_flight-*"))
        if not camera_dirs:
            raise FileNotFoundError(f"No camera_flight-* directory in {seq_path}")
        camera_dir = camera_dirs[0]

        # Find labels directory (optional)
        label_dirs = list(seq_path.glob("label_flight-*"))
        label_dir = label_dirs[0] if label_dirs else None

        # Load CSV data
        df = pd.read_csv(csv_path)

        # Extract pose columns
        required_cols = ["timestamp", "drone_x", "drone_y", "drone_z",
                         "drone_roll", "drone_pitch", "drone_yaw"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing column {col} in {csv_path}")

        timestamps = df["timestamp"].values
        positions = df[["drone_x", "drone_y", "drone_z"]].values
        orientations = df[["drone_roll", "drone_pitch", "drone_yaw"]].values

        # Convert to quaternions for internal consistency
        # Scipy uses scalar-last (x, y, z, w), we use scalar-first (w, x, y, z)
        quats = []
        for roll, pitch, yaw in orientations:
            r = Rotation.from_euler("xyz", [roll, pitch, yaw])
            q = r.as_quat()  # [x, y, z, w]
            quats.append([q[3], q[0], q[1], q[2]])  # [w, x, y, z]
        quats = np.array(quats, dtype=np.float32)

        # Combine into poses [N, 7]: xyz + quaternion
        poses = np.hstack([positions.astype(np.float32), quats])

        # Load image paths
        image_paths = sorted(camera_dir.glob("frame_*.jpg"))
        if not image_paths:
            image_paths = sorted(camera_dir.glob("*.jpg"))

        if len(image_paths) != len(timestamps):
            # Try to match by frame index
            image_paths = self._match_images_to_timestamps(
                camera_dir, timestamps, image_paths
            )

        # Load label paths if available
        label_paths: list[Path | None] = []
        if self.load_gate_labels and label_dir is not None:
            for img_path in image_paths:
                label_name = img_path.stem + ".txt"
                label_path = label_dir / label_name
                label_paths.append(label_path if label_path.exists() else None)
        else:
            label_paths = [None] * len(image_paths)

        # Store sequence data
        self._poses[seq_name] = poses
        self._timestamps[seq_name] = timestamps
        self._image_paths[seq_name] = image_paths
        self._label_paths[seq_name] = label_paths

        # Create sample pairs
        n_frames = len(image_paths)
        for i in range(0, n_frames - self.skip_frames, self.subsample_rate):
            j = i + self.skip_frames
            if j >= n_frames:
                break
            self.samples.append({
                "sequence": seq_name,
                "current_idx": i,
                "next_idx": j,
            })

    def _match_images_to_timestamps(
        self,
        _camera_dir: Path,
        timestamps: np.ndarray,
        image_paths: list[Path],
    ) -> list[Path]:
        """Match images to timestamps when counts don't match.

        Falls back to using first N images if frame indices don't align.
        """
        # Try to match by frame number in filename
        matched = []
        for i in range(len(timestamps)):
            # Look for frame_{i}.jpg or similar
            candidates = [p for p in image_paths if f"frame_{i}" in p.stem or f"_{i:04d}" in p.stem]
            if candidates:
                matched.append(candidates[0])
            elif i < len(image_paths):
                matched.append(image_paths[i])
            else:
                break
        return matched

    def _get_sample(self, idx: int) -> DroneSample:
        """Get a single sample by index.

        Args:
            idx: Sample index

        Returns:
            DroneSample with image, delta pose, and optional gate centroid
        """
        sample_info = self.samples[idx]
        seq_name = sample_info["sequence"]
        curr_idx = sample_info["current_idx"]
        next_idx = sample_info["next_idx"]

        # Get poses
        poses = self._poses[seq_name]
        pose_curr = poses[curr_idx]
        pose_next = poses[next_idx]

        # Compute delta pose
        delta_pose = self._compute_delta_pose(pose_curr, pose_next)

        # Load and transform image
        image_path = self._image_paths[seq_name][curr_idx]
        image = self._load_image(image_path)
        image = self._apply_transform(image)

        # Get timestamp (convert to ns only if needed)
        ts = self._timestamps[seq_name][curr_idx]
        if ts < 1e12:  # Likely in seconds
            ts = ts * 1e9
        timestamp = int(ts)

        # Load gate label if available
        gate_centroid = None
        gate_visible = False
        gate_corners = None
        corner_visibility = None
        label_path = self._label_paths[seq_name][curr_idx]
        if label_path is not None:
            gate_centroid, gate_visible, gate_corners, corner_visibility = (
                self._load_gate_label(label_path)
            )

        return DroneSample(
            image=image,
            delta_pose=torch.tensor(delta_pose, dtype=torch.float32),
            timestamp=timestamp,
            gate_centroid=gate_centroid,
            gate_visible=gate_visible,
            gate_corners=gate_corners,
            corner_visibility=corner_visibility,
        )

    def _compute_delta_pose(
        self,
        pose_curr: np.ndarray,
        pose_next: np.ndarray,
    ) -> np.ndarray:
        """Compute delta pose between two poses.

        Args:
            pose_curr: Current pose [7] - xyz + quaternion (w, x, y, z)
            pose_next: Next pose [7]

        Returns:
            Delta pose [6] - (tx, ty, tz, rx, ry, rz) in meters and radians
        """
        # Extract positions and quaternions
        pos_curr = pose_curr[:3]
        pos_next = pose_next[:3]
        quat_curr = pose_curr[3:]  # [w, x, y, z]
        quat_next = pose_next[3:]

        # Delta position in world frame
        delta_pos = pos_next - pos_curr

        # Convert quaternions to scipy format [x, y, z, w]
        q_curr = [quat_curr[1], quat_curr[2], quat_curr[3], quat_curr[0]]
        q_next = [quat_next[1], quat_next[2], quat_next[3], quat_next[0]]

        # Compute relative rotation: R_delta = R_next * R_curr^-1
        r_curr = Rotation.from_quat(q_curr)
        r_next = Rotation.from_quat(q_next)
        r_delta = r_next * r_curr.inv()

        # Convert to axis-angle (rotation vector)
        delta_rot = r_delta.as_rotvec()

        return np.concatenate([delta_pos, delta_rot]).astype(np.float32)

    def _load_gate_label(
        self, label_path: Path
    ) -> tuple[torch.Tensor | None, bool, torch.Tensor | None, torch.Tensor | None]:
        """Load gate centroid and corners from YOLO label file.

        TII Racing YOLO format with corners:
        0 cx cy w h tlx tly tlv trx try trv brx bry brv blx bly blv

        Where:
        - cx, cy: normalized center coordinates
        - w, h: normalized width/height
        - tl/tr/br/bl: top-left, top-right, bottom-right, bottom-left corners
        - tlx, tly: corner x, y coordinates (normalized)
        - tlv: corner visibility (0 or 1)

        Args:
            label_path: Path to label .txt file

        Returns:
            Tuple of (gate_centroid [2], gate_visible, gate_corners [4,2], corner_visibility [4])
        """
        try:
            with open(label_path, "r") as f:
                lines = f.readlines()

            if not lines:
                return None, False, None, None

            # Parse first line (assuming one gate per frame)
            parts = lines[0].strip().split()
            if len(parts) < 5:
                return None, False, None, None

            # YOLO format: class cx cy w h ...
            cx = float(parts[1])
            cy = float(parts[2])
            centroid = torch.tensor([cx, cy], dtype=torch.float32)

            # Check for corner annotations (17 total values: class + cx cy w h + 4 corners × 3)
            corners = None
            visibility = None
            if len(parts) >= 17:
                # Parse 4 corners: tl, tr, br, bl (each has x, y, visibility)
                corner_data = []
                vis_data = []
                for i, offset in enumerate([5, 8, 11, 14]):  # Starting indices for each corner
                    corner_x = float(parts[offset])
                    corner_y = float(parts[offset + 1])
                    corner_vis = float(parts[offset + 2])
                    corner_data.append([corner_x, corner_y])
                    vis_data.append(corner_vis)

                corners = torch.tensor(corner_data, dtype=torch.float32)  # [4, 2]
                visibility = torch.tensor(vis_data, dtype=torch.float32)  # [4]

            return centroid, True, corners, visibility

        except Exception:
            return None, False, None, None

    def get_sequence_info(self) -> dict[str, dict]:
        """Get information about loaded sequences.

        Returns:
            Dictionary mapping sequence names to info dicts
        """
        info = {}
        for seq_name in self._poses.keys():
            n_frames = len(self._image_paths[seq_name])
            n_labeled = sum(1 for p in self._label_paths[seq_name] if p is not None)
            info[seq_name] = {
                "n_frames": n_frames,
                "n_labeled": n_labeled,
                "label_ratio": n_labeled / n_frames if n_frames > 0 else 0,
            }
        return info
