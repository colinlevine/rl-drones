"""Camera calibration utilities for drone racing datasets.

Provides dataclasses and loaders for camera intrinsic parameters and
distortion coefficients from EuRoC and UZH-FPV datasets.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


@dataclass
class CameraCalibration:
    """Camera intrinsic calibration parameters.

    Attributes:
        K: 3x3 camera intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        D: Distortion coefficients [k1, k2, p1, p2]
        resolution: Image resolution (width, height)
        distortion_model: "radtan" (radial-tangential) or "equidistant" (fisheye)
    """

    K: np.ndarray  # [3, 3] intrinsic matrix
    D: np.ndarray  # [4] distortion coefficients
    resolution: tuple[int, int]  # (width, height)
    distortion_model: str = "radtan"  # "radtan" or "equidistant"

    def __post_init__(self):
        """Validate calibration parameters."""
        if self.K.shape != (3, 3):
            raise ValueError(f"K must be 3x3, got {self.K.shape}")
        if self.D.shape != (4,):
            raise ValueError(f"D must have 4 elements, got {self.D.shape}")
        if self.distortion_model not in ("radtan", "equidistant"):
            raise ValueError(f"distortion_model must be 'radtan' or 'equidistant', got {self.distortion_model}")

    @property
    def fx(self) -> float:
        """Focal length in x."""
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        """Focal length in y."""
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        """Principal point x."""
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        """Principal point y."""
        return float(self.K[1, 2])

    def __repr__(self) -> str:
        return (
            f"CameraCalibration(\n"
            f"  fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}\n"
            f"  D={self.D}\n"
            f"  resolution={self.resolution}\n"
            f")"
        )


def load_euroc_calibration(
    seq_path: str | Path,
    camera: str = "cam0",
) -> CameraCalibration:
    """Load camera calibration from EuRoC MAV dataset.

    EuRoC stores calibration in YAML format at mav0/cam0/sensor.yaml.

    Expected format:
        camera:
          intrinsics: {fx: 458.654, fy: 457.296, cx: 367.215, cy: 248.375}
          distortion:
            parameters: {k1: -0.283, k2: 0.074, p1: 0.0002, p2: 1.76e-05}
          resolution: [752, 480]

    Args:
        seq_path: Path to EuRoC sequence directory (e.g., .../MH_01_easy)
        camera: Camera name ("cam0" or "cam1")

    Returns:
        CameraCalibration with intrinsics and distortion

    Raises:
        FileNotFoundError: If sensor.yaml not found
        ValueError: If calibration format is invalid
    """
    seq_path = Path(seq_path)

    # Handle both mav0/ prefix and direct layout
    sensor_yaml = seq_path / "mav0" / camera / "sensor.yaml"
    if not sensor_yaml.exists():
        sensor_yaml = seq_path / camera / "sensor.yaml"
    if not sensor_yaml.exists():
        raise FileNotFoundError(f"Calibration not found: {sensor_yaml}")

    with open(sensor_yaml, "r") as f:
        data = yaml.safe_load(f)

    # Parse intrinsics
    # EuRoC format can vary - handle both nested and flat structures
    if "camera" in data:
        cam_data = data["camera"]
    else:
        cam_data = data

    # Get intrinsics
    intrinsics = cam_data.get("intrinsics", {})
    if isinstance(intrinsics, dict):
        fx = intrinsics.get("fx", intrinsics.get("fu", 0))
        fy = intrinsics.get("fy", intrinsics.get("fv", 0))
        cx = intrinsics.get("cx", intrinsics.get("cu", 0))
        cy = intrinsics.get("cy", intrinsics.get("cv", 0))
    elif isinstance(intrinsics, list):
        # Alternative format: [fx, fy, cx, cy]
        fx, fy, cx, cy = intrinsics
    else:
        raise ValueError(f"Unknown intrinsics format: {intrinsics}")

    # Build intrinsic matrix
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ], dtype=np.float64)

    # Get distortion parameters
    # EuRoC format varies: can be nested under 'distortion' or flat 'distortion_coefficients'
    distortion = cam_data.get("distortion", {})
    distortion_coeffs = cam_data.get("distortion_coefficients", None)

    if distortion_coeffs is not None:
        # Flat format: distortion_coefficients: [k1, k2, p1, p2]
        k1, k2, p1, p2 = distortion_coeffs[:4]
    elif "parameters" in distortion:
        params = distortion["parameters"]
        if isinstance(params, dict):
            k1 = params.get("k1", 0)
            k2 = params.get("k2", 0)
            p1 = params.get("p1", 0)
            p2 = params.get("p2", 0)
        elif isinstance(params, list):
            k1, k2, p1, p2 = params[:4]
        else:
            raise ValueError(f"Unknown distortion format: {params}")
    elif "coefficients" in distortion:
        # Alternative naming
        coeffs = distortion["coefficients"]
        k1, k2, p1, p2 = coeffs[:4]
    elif isinstance(distortion, list):
        k1, k2, p1, p2 = distortion[:4]
    else:
        # No distortion
        k1, k2, p1, p2 = 0, 0, 0, 0

    D = np.array([k1, k2, p1, p2], dtype=np.float64)

    # Get resolution
    resolution = cam_data.get("resolution", [752, 480])
    if isinstance(resolution, list):
        resolution = tuple(resolution)

    return CameraCalibration(K=K, D=D, resolution=resolution)


def load_uzh_fpv_calibration(seq_path: str | Path, camera: str = "cam0") -> CameraCalibration:
    """Load camera calibration from UZH-FPV dataset.

    UZH-FPV calibration comes from Kalibr and is stored in YAML format.
    Looks for camchain*.yaml files in the sequence directory.

    Args:
        seq_path: Path to UZH-FPV sequence directory
        camera: Camera to load ("cam0" for left, "cam1" for right)

    Returns:
        CameraCalibration with intrinsics and distortion

    Raises:
        FileNotFoundError: If calibration file not found
        ValueError: If calibration format is invalid
    """
    seq_path = Path(seq_path)

    # Look for Kalibr camchain YAML files
    calib_path = None
    for pattern in ["camchain*cam.yaml", "camchain*.yaml", "*.yaml"]:
        matches = list(seq_path.glob(pattern))
        if matches:
            calib_path = matches[0]
            break

    if calib_path is None:
        raise FileNotFoundError(f"Calibration not found in {seq_path}")

    with open(calib_path, "r") as f:
        data = yaml.safe_load(f)

    if camera not in data:
        raise ValueError(f"Camera {camera} not found in {calib_path}")

    cam_data = data[camera]

    # Parse Kalibr format: intrinsics is [fx, fy, cx, cy]
    intrinsics = cam_data.get("intrinsics", [])
    if len(intrinsics) < 4:
        raise ValueError(f"Invalid intrinsics in {calib_path}")

    fx, fy, cx, cy = intrinsics[:4]

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ], dtype=np.float64)

    # Parse distortion coefficients
    distortion = cam_data.get("distortion_coeffs", [0, 0, 0, 0])
    D = np.array(distortion[:4], dtype=np.float64)

    # Get distortion model from Kalibr YAML
    kalibr_model = cam_data.get("distortion_model", "equidistant")
    distortion_model = "equidistant" if kalibr_model == "equidistant" else "radtan"

    # Get resolution
    resolution = cam_data.get("resolution", [640, 480])
    resolution = tuple(resolution)

    return CameraCalibration(K=K, D=D, resolution=resolution, distortion_model=distortion_model)


def load_tii_racing_calibration(root_path: str | Path) -> CameraCalibration:
    """Load camera calibration from TII-Racing dataset.

    TII-Racing calibration is stored in JSON format in the camera_calibration/ directory.
    Files are named by trajectory type: calib_ap-ellipse-lemniscate.json, etc.

    JSON format:
        {
            "mtx": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            "dist": [k1, k2, p1, p2, k3]
        }

    Args:
        root_path: Path to TII-Racing root directory (containing camera_calibration/)

    Returns:
        CameraCalibration with intrinsics and distortion

    Raises:
        FileNotFoundError: If no calibration file found
        ValueError: If calibration format is invalid
    """
    root_path = Path(root_path)

    # Look for calibration JSON files
    calib_dir = root_path / "camera_calibration"
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration directory not found: {calib_dir}")

    # Find any calib_*.json file (prefer the general one)
    calib_files = list(calib_dir.glob("calib_*.json"))
    if not calib_files:
        raise FileNotFoundError(f"No calibration files found in {calib_dir}")

    # Prefer the general calibration if available
    calib_path = None
    for f in calib_files:
        if "ellipse-lemniscate" in f.name:
            calib_path = f
            break
    if calib_path is None:
        calib_path = calib_files[0]

    with open(calib_path, "r") as f:
        data = json.load(f)

    # Parse intrinsic matrix
    if "mtx" not in data:
        raise ValueError(f"Missing 'mtx' in calibration file: {calib_path}")

    mtx = np.array(data["mtx"], dtype=np.float64)
    if mtx.shape != (3, 3):
        raise ValueError(f"Invalid intrinsic matrix shape: {mtx.shape}")

    # Parse distortion coefficients (take first 4 for our format)
    dist = data.get("dist", [[0, 0, 0, 0, 0]])[0]
    if len(dist) < 4:
        dist = list(dist) + [0] * (4 - len(dist))
    D = np.array(dist[:4], dtype=np.float64)

    # TII-Racing uses standard radtan model
    # Resolution not in calibration file - use typical drone camera resolution
    # Could be extracted from actual images if needed
    resolution = (640, 480)

    return CameraCalibration(K=mtx, D=D, resolution=resolution, distortion_model="radtan")
