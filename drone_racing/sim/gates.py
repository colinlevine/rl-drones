"""
Gate system for GPU-accelerated drone racing simulation.

Handles gate geometry, pass detection, and collision detection.
Includes both the Gate data class and batched GateSystemTorch.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


# =============================================================================
# Gate Data Class
# =============================================================================


@dataclass
class Gate:
    """
    Racing gate with collision and pass detection.

    Gate frame:
    - Origin at gate center
    - X-axis: right (width direction)
    - Y-axis: up (height direction)
    - Z-axis: forward (pass-through direction)
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros(3))  # World frame
    yaw: float = 0.0  # Rotation around world Z-axis [rad]
    width: float = 1.5  # Inner opening width [m]
    height: float = 1.5  # Inner opening height [m]
    thickness: float = 0.3  # Collision zone thickness [m]
    frame_width: float = 0.15  # Width of gate frame [m]

    def __post_init__(self):
        """Compute rotation matrix."""
        self._update_rotation()

    def _update_rotation(self):
        """Update rotation matrix from yaw."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        # Gate frame: X=right, Y=up, Z=forward
        # World frame: X=east, Y=north, Z=up
        # For yaw=0: gate faces +Y (north), gate-up = +Z (world up)
        self.rotation = np.array(
            [
                [c, 0, -s],  # Gate X -> horizontal, rotated
                [s, 0, c],   # Gate Z (forward) -> horizontal, rotated
                [0, 1, 0],   # Gate Y (up) -> world Z
            ]
        )

    def world_to_gate(self, point_world: np.ndarray) -> np.ndarray:
        """Transform point from world frame to gate frame."""
        return self.rotation.T @ (point_world - self.position)

    def gate_to_world(self, point_gate: np.ndarray) -> np.ndarray:
        """Transform point from gate frame to world frame."""
        return self.rotation @ point_gate + self.position

    def get_corners_gate(self) -> np.ndarray:
        """
        Get gate corner positions in gate frame.

        Returns:
            corners: [4, 3] array with corners in order:
                     [top-left, top-right, bottom-right, bottom-left]
        """
        hw = self.width / 2
        hh = self.height / 2
        return np.array(
            [
                [-hw, hh, 0],  # Top-left
                [hw, hh, 0],  # Top-right
                [hw, -hh, 0],  # Bottom-right
                [-hw, -hh, 0],  # Bottom-left
            ]
        )

    def get_corners_world(self) -> np.ndarray:
        """
        Get gate corner positions in world frame.

        Returns:
            corners: [4, 3] array
        """
        corners_gate = self.get_corners_gate()
        return np.array([self.gate_to_world(c) for c in corners_gate])

    def get_forward_vector(self) -> np.ndarray:
        """Get the forward direction of the gate (pass-through direction)."""
        return self.rotation @ np.array([0, 0, 1])

    def check_pass(
        self, current_pos: np.ndarray, prev_pos: np.ndarray
    ) -> bool:
        """
        Check if drone passed through gate between two positions.

        Args:
            current_pos: Current drone position (world frame)
            prev_pos: Previous drone position (world frame)

        Returns:
            True if drone passed through the gate opening
        """
        # Transform to gate frame
        pos_gate = self.world_to_gate(current_pos)
        prev_gate = self.world_to_gate(prev_pos)

        # Check if crossed gate plane (z sign change from negative to positive)
        crossed = prev_gate[2] < 0 and pos_gate[2] >= 0

        if not crossed:
            return False

        # Interpolate to find crossing point
        t = -prev_gate[2] / (pos_gate[2] - prev_gate[2] + 1e-8)
        crossing_point = prev_gate + t * (pos_gate - prev_gate)

        # Check if within opening
        within_x = abs(crossing_point[0]) < self.width / 2
        within_y = abs(crossing_point[1]) < self.height / 2

        return within_x and within_y

    def check_collision(self, pos: np.ndarray, drone_radius: float = 0.15) -> bool:
        """
        Check if drone collides with gate frame.

        Args:
            pos: Drone position (world frame)
            drone_radius: Collision radius of drone [m]

        Returns:
            True if collision detected
        """
        pos_gate = self.world_to_gate(pos)

        # Check if in collision zone (near gate plane)
        in_z_range = abs(pos_gate[2]) < (self.thickness / 2 + drone_radius)
        if not in_z_range:
            return False

        # Check if outside inner opening but inside outer boundary
        hw = self.width / 2
        hh = self.height / 2
        outer_hw = hw + self.frame_width + drone_radius
        outer_hh = hh + self.frame_width + drone_radius

        in_x_frame = hw - drone_radius < abs(pos_gate[0]) < outer_hw
        in_y_frame = hh - drone_radius < abs(pos_gate[1]) < outer_hh
        in_x_bounds = abs(pos_gate[0]) < outer_hw
        in_y_bounds = abs(pos_gate[1]) < outer_hh

        # Collision with vertical bars
        if in_x_frame and in_y_bounds:
            return True

        # Collision with horizontal bars
        if in_y_frame and in_x_bounds:
            return True

        return False

    def distance_to_center(self, pos: np.ndarray) -> float:
        """Get distance from position to gate center."""
        return float(np.linalg.norm(pos - self.position))

    def signed_distance_along_forward(self, pos: np.ndarray) -> float:
        """
        Get signed distance along gate forward direction.

        Negative = in front of gate (approaching)
        Positive = behind gate (passed)
        """
        pos_gate = self.world_to_gate(pos)
        return float(pos_gate[2])


# =============================================================================
# Track Generation Functions
# =============================================================================


def create_oval_track(
    radius: float = 10.0, height: float = 2.3, num_gates: int = 4
) -> list[Gate]:
    """Create an oval racing track."""
    gates = []
    for i in range(num_gates):
        angle = 2 * np.pi * i / num_gates
        pos = np.array([radius * np.cos(angle), radius * np.sin(angle), height])
        # Gate faces tangent to oval (perpendicular to radius)
        yaw = angle + np.pi / 2
        gates.append(Gate(position=pos, yaw=yaw))
    return gates


def create_figure8_track(
    size: float = 10.0, height: float = 2.3
) -> list[Gate]:
    """Create a figure-8 racing track."""
    gates = [
        Gate(position=np.array([0, size / 2, height]), yaw=0),
        Gate(position=np.array([size / 2, 0, height]), yaw=-np.pi / 2),
        Gate(position=np.array([0, -size / 2, height]), yaw=np.pi),
        Gate(position=np.array([-size / 2, 0, height + 0.5]), yaw=np.pi / 2),
        Gate(position=np.array([0, size / 2, height + 1]), yaw=0),
        Gate(position=np.array([-size / 2, 0, height + 0.5]), yaw=-np.pi / 2),
        Gate(position=np.array([0, -size / 2, height]), yaw=np.pi),
        Gate(position=np.array([size / 2, 0, height]), yaw=np.pi / 2),
    ]
    return gates


def create_split_s_track(height: float = 2.3) -> list[Gate]:
    """Create a Split-S maneuver track (from Swift paper)."""
    gates = [
        Gate(position=np.array([0, 0, height]), yaw=0),
        Gate(position=np.array([5, 0, height]), yaw=0),
        Gate(position=np.array([10, 0, height - 0.3]), yaw=0),
        Gate(position=np.array([15, 0, 1.8]), yaw=np.pi),  # Low inverted gate at minimum 1.8m
        Gate(position=np.array([10, 0, height - 0.3]), yaw=np.pi),
        Gate(position=np.array([5, 0, height]), yaw=0),
    ]
    return gates


def create_random_track(
    num_gates: int = 7,
    arena_size: float = 25.0,
    min_height: float = 1.8,
    max_height: float = 4.0,
    min_spacing: float = 5.0,
    rng: Optional[np.random.Generator] = None,
) -> list[Gate]:
    """
    Generate a random racing track.

    Args:
        num_gates: Number of gates
        arena_size: Size of arena (square)
        min_height: Minimum gate height
        max_height: Maximum gate height
        min_spacing: Minimum distance between gates
        rng: Random number generator
    """
    if rng is None:
        rng = np.random.default_rng()

    gates = []
    positions = []

    for _ in range(num_gates):
        # Try to place gate with minimum spacing
        for _ in range(100):  # Max attempts
            pos = np.array(
                [
                    rng.uniform(-arena_size / 2, arena_size / 2),
                    rng.uniform(-arena_size / 2, arena_size / 2),
                    rng.uniform(min_height, max_height),
                ]
            )

            # Check spacing
            valid = True
            for other_pos in positions:
                if np.linalg.norm(pos - other_pos) < min_spacing:
                    valid = False
                    break

            if valid:
                positions.append(pos)
                break
        else:
            # Failed to place, use random position anyway
            positions.append(pos)

        yaw = rng.uniform(-np.pi, np.pi)
        gates.append(Gate(position=pos, yaw=yaw))

    return gates


def create_straight_track(
    num_gates: int = 5, spacing: float = 8.0, height: float = 2.3
) -> list[Gate]:
    """Create a straight-line track for testing."""
    gates = []
    for i in range(num_gates):
        pos = np.array([0, i * spacing, height])
        gates.append(Gate(position=pos, yaw=0))
    return gates


def create_circle_track(height: float = 2.3) -> list[Gate]:
    """Create a circular track with curves and height changes."""
    gates = [
        # Start section - gentle intro
        Gate(position=np.array([0, 8, height]), yaw=0),
        Gate(position=np.array([0, 16, height]), yaw=0),
        # Right turn with climb
        Gate(position=np.array([6, 22, height + 0.5]), yaw=-np.pi / 4),
        Gate(position=np.array([12, 24, height + 1.0]), yaw=-np.pi / 2),
        # Descent and left turn
        Gate(position=np.array([18, 18, height + 0.5]), yaw=-3 * np.pi / 4),
        Gate(position=np.array([20, 10, height]), yaw=np.pi),
        # Sharp left, low pass
        Gate(position=np.array([14, 4, height - 0.5]), yaw=3 * np.pi / 4),
        Gate(position=np.array([6, 2, height]), yaw=np.pi / 2),
    ]
    return gates


def create_drl_track(height: float = 2.3) -> list[Gate]:
    """Create a DRL (Drone Racing League) style evaluation track.

    Features 12 gates with:
    - Rapid altitude changes (1.5m to 4.5m)
    - Hairpin turns and banking maneuvers
    - Dive gate section (rapid descent)
    - Launch gate section (rapid climb)
    - Low-altitude technical section

    Total flight path: ~120m
    """
    gates = [
        # Start section - speed buildup
        Gate(position=np.array([0, 5, height]), yaw=0),
        Gate(position=np.array([0, 15, height]), yaw=0),

        # Launch section - rapid climb
        Gate(position=np.array([0, 25, height + 1.2]), yaw=0),
        Gate(position=np.array([5, 32, height + 2.2]), yaw=-np.pi / 4),

        # High altitude sweeping turn
        Gate(position=np.array([12, 35, height + 1.2]), yaw=-np.pi / 2),

        # Dive section - rapid descent
        Gate(position=np.array([18, 30, height - 0.3]), yaw=-3 * np.pi / 4),

        # Low pass - minimum altitude technical section
        Gate(position=np.array([20, 20, height - 0.8]), yaw=np.pi),

        # Climbing escape with left turn
        Gate(position=np.array([18, 10, height - 0.3]), yaw=3 * np.pi / 4),

        # Hairpin turn
        Gate(position=np.array([10, 5, height + 0.7]), yaw=np.pi / 2),
        Gate(position=np.array([5, 10, height + 1.2]), yaw=np.pi / 4),

        # Recovery and finish
        Gate(position=np.array([0, 18, height + 0.2]), yaw=0),
        Gate(position=np.array([0, 28, height]), yaw=0),
    ]
    return gates


# =============================================================================
# Batched Gate System (GPU)
# =============================================================================


class GateSystemTorch:
    """
    Batched gate system for GPU-accelerated simulation.

    All envs share the same track geometry but have independent
    gate progress tracking.
    """

    def __init__(
        self,
        gates: list[Gate],
        num_envs: int = 256,
        device: str = "cuda",
    ):
        """Initialize batched gate system.

        Args:
            gates: List of Gate objects defining the track
            num_envs: Number of parallel environments
            device: Device for tensors
        """
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.total_gates = len(gates)
        self.gates = gates  # Keep original gates for geometry access

        # Pre-compute gate geometry tensors (shared across all envs)
        self._build_gate_tensors(gates)

        # Per-env tracking [batch]
        self.current_gate_idx = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.gates_passed = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def _build_gate_tensors(self, gates: list[Gate]):
        """Pre-compute gate geometry as GPU tensors."""
        n = len(gates)

        # Gate positions [num_gates, 3]
        positions_np = np.array([g.position for g in gates], dtype=np.float32)
        self.gate_positions = torch.tensor(
            positions_np,
            device=self.device,
            dtype=torch.float32,
        )

        # Gate rotation matrices [num_gates, 3, 3]
        rotations_np = np.stack([g.rotation for g in gates]).astype(np.float32)
        self.gate_rotations = torch.tensor(
            rotations_np,
            device=self.device,
            dtype=torch.float32,
        )

        # Gate dimensions (assume same for all gates)
        self.gate_width = gates[0].width
        self.gate_height = gates[0].height
        self.gate_thickness = gates[0].thickness
        self.gate_frame_width = gates[0].frame_width

        # Forward vectors [num_gates, 3]
        # Gate forward is local Z, transform to world frame: R @ [0, 0, 1]
        forward_local = torch.tensor([0., 0., 1.], device=self.device, dtype=torch.float32)
        self.gate_forwards = torch.einsum('nij,j->ni', self.gate_rotations, forward_local)

    def reset(self, env_ids: Optional[torch.Tensor] = None):
        """Reset gate tracking for specified environments.

        Args:
            env_ids: [N] indices of envs to reset, or None for all
        """
        if env_ids is None:
            self.current_gate_idx.zero_()
            self.gates_passed.zero_()
        else:
            self.current_gate_idx[env_ids] = 0
            self.gates_passed[env_ids] = 0

    def world_to_gate_batch(
        self,
        pos: torch.Tensor,
        gate_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Transform positions from world frame to gate frame.

        Args:
            pos: [batch, 3] world positions
            gate_idx: [batch] gate indices

        Returns:
            [batch, 3] positions in gate frame
        """
        # Get gate positions and rotations for each env
        gate_pos = self.gate_positions[gate_idx]  # [batch, 3]
        gate_rot = self.gate_rotations[gate_idx]  # [batch, 3, 3]

        # Transform: R.T @ (pos - gate_pos)
        delta = pos - gate_pos
        pos_gate = torch.einsum('bij,bj->bi', gate_rot.transpose(-1, -2), delta)

        return pos_gate

    def check_pass_batch(
        self,
        current_pos: torch.Tensor,
        prev_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Check if drones passed through their current target gate.

        Args:
            current_pos: [batch, 3] current positions
            prev_pos: [batch, 3] previous positions

        Returns:
            [batch] bool tensor indicating gate passes
        """
        # Transform to gate frame
        pos_gate = self.world_to_gate_batch(current_pos, self.current_gate_idx)
        prev_gate = self.world_to_gate_batch(prev_pos, self.current_gate_idx)

        # Check if crossed gate plane (z sign change from negative to positive)
        crossed = (prev_gate[:, 2] < 0) & (pos_gate[:, 2] >= 0)

        # Interpolate to find crossing point
        dz = pos_gate[:, 2] - prev_gate[:, 2]
        # Avoid division by zero
        t = torch.where(
            torch.abs(dz) > 1e-8,
            -prev_gate[:, 2] / dz,
            torch.zeros_like(dz),
        )
        crossing_point = prev_gate + t.unsqueeze(-1) * (pos_gate - prev_gate)

        # Check if within opening
        within_x = torch.abs(crossing_point[:, 0]) < self.gate_width / 2
        within_y = torch.abs(crossing_point[:, 1]) < self.gate_height / 2

        passed = crossed & within_x & within_y

        # Update gate indices for passed envs
        passed_envs = passed.nonzero(as_tuple=True)[0]
        if len(passed_envs) > 0:
            self.gates_passed[passed_envs] += 1
            self.current_gate_idx[passed_envs] = (
                self.current_gate_idx[passed_envs] + 1
            ) % self.total_gates

        return passed

    def check_collision_batch(
        self,
        pos: torch.Tensor,
        drone_radius: float = 0.15,
    ) -> torch.Tensor:
        """Check collision with any gate.

        Args:
            pos: [batch, 3] drone positions
            drone_radius: Collision radius of drone

        Returns:
            [batch] bool tensor indicating collisions
        """
        # Check collision with all gates (vectorized)
        batch_size = pos.shape[0]
        collision = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        for gate_idx in range(self.total_gates):
            # Get gate geometry
            gate_pos = self.gate_positions[gate_idx]  # [3]
            gate_rot = self.gate_rotations[gate_idx]  # [3, 3]

            # Transform all positions to this gate's frame
            delta = pos - gate_pos.unsqueeze(0)
            pos_gate = torch.einsum('ij,bj->bi', gate_rot.T, delta)

            # Check if in collision zone (near gate plane)
            in_z_range = torch.abs(pos_gate[:, 2]) < (self.gate_thickness / 2 + drone_radius)

            # Check if outside inner opening but inside outer boundary
            hw = self.gate_width / 2
            hh = self.gate_height / 2
            outer_hw = hw + self.gate_frame_width + drone_radius
            outer_hh = hh + self.gate_frame_width + drone_radius

            abs_x = torch.abs(pos_gate[:, 0])
            abs_y = torch.abs(pos_gate[:, 1])

            in_x_frame = (abs_x > hw - drone_radius) & (abs_x < outer_hw)
            in_y_frame = (abs_y > hh - drone_radius) & (abs_y < outer_hh)
            in_x_bounds = abs_x < outer_hw
            in_y_bounds = abs_y < outer_hh

            # Collision with vertical bars
            vert_collision = in_z_range & in_x_frame & in_y_bounds

            # Collision with horizontal bars
            horiz_collision = in_z_range & in_y_frame & in_x_bounds

            collision = collision | vert_collision | horiz_collision

        return collision

    def get_current_gate_positions(self) -> torch.Tensor:
        """Get positions of current target gates for all envs.

        Returns:
            [batch, 3] gate positions
        """
        return self.gate_positions[self.current_gate_idx]

    def get_current_gate_forwards(self) -> torch.Tensor:
        """Get forward vectors of current target gates.

        Returns:
            [batch, 3] forward unit vectors
        """
        return self.gate_forwards[self.current_gate_idx]

    def get_relative_pose_batch(
        self,
        drone_pos: torch.Tensor,
        drone_orientation: torch.Tensor,
    ) -> torch.Tensor:
        """Get pose of current gate relative to each drone.

        Args:
            drone_pos: [batch, 3] drone positions
            drone_orientation: [batch, 4] drone orientations (quaternion)

        Returns:
            [batch, 6] relative pose (tx, ty, tz, rx, ry, rz)
        """
        from .dynamics import quaternion_to_rotation_matrix_batch

        # Get current gate positions [batch, 3]
        gate_pos = self.gate_positions[self.current_gate_idx]

        # Get drone rotation matrices [batch, 3, 3]
        R_drone = quaternion_to_rotation_matrix_batch(drone_orientation)

        # Translation: gate position in drone frame
        delta_world = gate_pos - drone_pos
        translation = torch.einsum('bij,bj->bi', R_drone.transpose(-1, -2), delta_world)

        # Get gate rotation matrices [batch, 3, 3]
        R_gate = self.gate_rotations[self.current_gate_idx]

        # Relative rotation: R_drone.T @ R_gate
        R_relative = torch.einsum('bij,bjk->bik', R_drone.transpose(-1, -2), R_gate)

        # Extract Euler angles from relative rotation
        # rx = atan2(R[2,1], R[2,2])
        # ry = asin(-clip(R[2,0], -1, 1))
        # rz = atan2(R[1,0], R[0,0])
        rx = torch.atan2(R_relative[:, 2, 1], R_relative[:, 2, 2])
        ry = torch.asin(torch.clamp(-R_relative[:, 2, 0], -1.0, 1.0))
        rz = torch.atan2(R_relative[:, 1, 0], R_relative[:, 0, 0])

        rotation = torch.stack([rx, ry, rz], dim=-1)

        return torch.cat([translation, rotation], dim=-1)

    def distance_to_current_gate(self, pos: torch.Tensor) -> torch.Tensor:
        """Get distance to current target gate for each env.

        Args:
            pos: [batch, 3] drone positions

        Returns:
            [batch] distances
        """
        gate_pos = self.gate_positions[self.current_gate_idx]
        return torch.norm(pos - gate_pos, dim=-1)
