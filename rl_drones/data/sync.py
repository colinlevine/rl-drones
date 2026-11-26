"""Timestamp synchronization utilities for multi-sensor data.

Quaternion Convention
---------------------
This module uses the **Hamiltonian quaternion convention** with scalar-first
ordering: ``[qw, qx, qy, qz]`` where ``qw`` is the real/scalar component.

**Important:** scipy.spatial.transform.Rotation uses scalar-last (xyzw) format
internally. All conversions between our wxyz format and scipy's xyzw format
are handled within this module's functions. When using these functions, always
provide quaternions in wxyz format.

Interpolation Methods
---------------------
- **Positions**: Linear interpolation via scipy.interpolate.interp1d
- **IMU data**: Linear interpolation (angular velocity, linear acceleration)
- **Quaternions**: Spherical Linear Interpolation (SLERP) via scipy Rotation/Slerp
  - SLERP preserves unit quaternion constraints and provides smooth rotation paths

Timestamps
----------
All timestamps are in **nanoseconds** (int64) for precision. Internal
calculations convert to seconds (float64) for numerical stability during
interpolation.
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import interp1d


def find_nearest_timestamp(
    query_ts: int,
    reference_ts: np.ndarray,
    tolerance_ns: int,
) -> int | None:
    """Find the nearest timestamp within tolerance.

    Args:
        query_ts: Query timestamp in nanoseconds
        reference_ts: Array of reference timestamps in nanoseconds
        tolerance_ns: Maximum allowed difference in nanoseconds

    Returns:
        Index of nearest timestamp, or None if none within tolerance
    """
    diffs = np.abs(reference_ts - query_ts)
    min_idx = np.argmin(diffs)

    if diffs[min_idx] <= tolerance_ns:
        return int(min_idx)
    return None


def interpolate_poses(
    query_timestamps: np.ndarray,
    pose_timestamps: np.ndarray,
    positions: np.ndarray,
    quaternions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate poses to query timestamps.

    Uses linear interpolation for positions and SLERP for quaternions.

    Args:
        query_timestamps: Timestamps to interpolate to (ns)
        pose_timestamps: Original pose timestamps (ns)
        positions: Position array [N, 3] (x, y, z)
        quaternions: Quaternion array [N, 4] (w, x, y, z)

    Returns:
        Tuple of (interpolated_positions, interpolated_quaternions)
    """
    # Convert to seconds for numerical stability
    query_t = query_timestamps.astype(np.float64) / 1e9
    pose_t = pose_timestamps.astype(np.float64) / 1e9

    # Filter query timestamps to valid range
    valid_mask = (query_t >= pose_t[0]) & (query_t <= pose_t[-1])
    if not valid_mask.any():
        raise ValueError("No query timestamps within pose timestamp range")

    # Linear interpolation for positions
    pos_interp = interp1d(pose_t, positions, axis=0, kind="linear")
    interp_positions = np.zeros((len(query_t), 3))
    interp_positions[valid_mask] = pos_interp(query_t[valid_mask])

    # SLERP for quaternions
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])  # scipy uses xyzw
    slerp = Slerp(pose_t, rotations)

    interp_quaternions = np.zeros((len(query_t), 4))
    interp_rotations = slerp(query_t[valid_mask])
    quat_xyzw = interp_rotations.as_quat()
    # Convert back to wxyz
    interp_quaternions[valid_mask] = quat_xyzw[:, [3, 0, 1, 2]]

    return interp_positions, interp_quaternions


def interpolate_imu(
    query_timestamps: np.ndarray,
    imu_timestamps: np.ndarray,
    angular_velocity: np.ndarray,
    linear_acceleration: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate IMU data to query timestamps.

    Args:
        query_timestamps: Timestamps to interpolate to (ns)
        imu_timestamps: Original IMU timestamps (ns)
        angular_velocity: Angular velocity [N, 3] (rad/s)
        linear_acceleration: Linear acceleration [N, 3] (m/s^2)

    Returns:
        Tuple of (interpolated_angular_vel, interpolated_linear_accel)
    """
    query_t = query_timestamps.astype(np.float64) / 1e9
    imu_t = imu_timestamps.astype(np.float64) / 1e9

    valid_mask = (query_t >= imu_t[0]) & (query_t <= imu_t[-1])

    gyro_interp = interp1d(imu_t, angular_velocity, axis=0, kind="linear")
    accel_interp = interp1d(imu_t, linear_acceleration, axis=0, kind="linear")

    interp_gyro = np.zeros((len(query_t), 3))
    interp_accel = np.zeros((len(query_t), 3))

    interp_gyro[valid_mask] = gyro_interp(query_t[valid_mask])
    interp_accel[valid_mask] = accel_interp(query_t[valid_mask])

    return interp_gyro, interp_accel


def compute_delta_pose(
    pos1: np.ndarray,
    quat1: np.ndarray,
    pos2: np.ndarray,
    quat2: np.ndarray,
) -> np.ndarray:
    """Compute relative pose from frame 1 to frame 2.

    Returns the transformation that takes a point in frame 1 to frame 2.

    Args:
        pos1: Position of frame 1 [3] (x, y, z)
        quat1: Quaternion of frame 1 [4] (w, x, y, z)
        pos2: Position of frame 2 [3]
        quat2: Quaternion of frame 2 [4]

    Returns:
        Delta pose [6] (tx, ty, tz, rx, ry, rz) in meters and radians
    """
    # Convert to scipy Rotation (xyzw format)
    R1 = Rotation.from_quat([quat1[1], quat1[2], quat1[3], quat1[0]])
    R2 = Rotation.from_quat([quat2[1], quat2[2], quat2[3], quat2[0]])

    # Relative rotation: R_delta = R1^(-1) * R2
    R_delta = R1.inv() * R2

    # Relative translation in frame 1's coordinate system
    delta_pos_world = pos2 - pos1
    delta_pos_local = R1.inv().apply(delta_pos_world)

    # Convert rotation to Euler angles (roll, pitch, yaw)
    euler = R_delta.as_euler("xyz")  # Returns [rx, ry, rz]

    return np.concatenate([delta_pos_local, euler]).astype(np.float32)


def quaternion_to_euler(quaternion: np.ndarray) -> np.ndarray:
    """Convert quaternion to Euler angles.

    Args:
        quaternion: Quaternion [4] (w, x, y, z) or [N, 4]

    Returns:
        Euler angles [3] (rx, ry, rz) in radians or [N, 3]
    """
    if quaternion.ndim == 1:
        quat_xyzw = [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
        return Rotation.from_quat(quat_xyzw).as_euler("xyz")

    # Batch processing
    quat_xyzw = quaternion[:, [1, 2, 3, 0]]
    return Rotation.from_quat(quat_xyzw).as_euler("xyz")


def euler_to_quaternion(euler: np.ndarray) -> np.ndarray:
    """Convert Euler angles to quaternion.

    Args:
        euler: Euler angles [3] (rx, ry, rz) in radians or [N, 3]

    Returns:
        Quaternion [4] (w, x, y, z) or [N, 4]
    """
    rot = Rotation.from_euler("xyz", euler)
    quat_xyzw = rot.as_quat()

    if euler.ndim == 1:
        return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

    # Batch: convert from xyzw to wxyz
    return quat_xyzw[:, [3, 0, 1, 2]]


def pose_to_matrix(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Convert pose to 4x4 transformation matrix.

    Args:
        position: Position [3] (x, y, z)
        quaternion: Quaternion [4] (w, x, y, z)

    Returns:
        4x4 transformation matrix
    """
    R = Rotation.from_quat([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
    T = np.eye(4)
    T[:3, :3] = R.as_matrix()
    T[:3, 3] = position
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert 4x4 transformation matrix to pose.

    Args:
        T: 4x4 transformation matrix

    Returns:
        Tuple of (position [3], quaternion [4] in wxyz)
    """
    position = T[:3, 3]
    R = Rotation.from_matrix(T[:3, :3])
    quat_xyzw = R.as_quat()
    quaternion = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    return position, quaternion
