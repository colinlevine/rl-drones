"""
Gate system for drone racing simulation.

Handles gate geometry, pass detection, and collision detection.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .dynamics import quaternion_to_rotation_matrix, euler_to_quaternion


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
                [c, 0, -s],  # Gate X → horizontal, rotated
                [s, 0, c],   # Gate Z (forward) → horizontal, rotated
                [0, 1, 0],   # Gate Y (up) → world Z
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


class GateSystem:
    """
    Manages multiple gates in a racing track.

    Tracks current target gate, pass detection, and collisions.
    """

    def __init__(self, gates: list[Gate]):
        """
        Initialize gate system.

        Args:
            gates: List of gates in order
        """
        self.gates = gates
        self.current_gate_idx = 0
        self.gates_passed = 0
        self.total_gates = len(gates)

    def reset(self):
        """Reset gate tracking."""
        self.current_gate_idx = 0
        self.gates_passed = 0

    @property
    def current_gate(self) -> Gate:
        """Get current target gate."""
        return self.gates[self.current_gate_idx]

    @property
    def next_gate(self) -> Optional[Gate]:
        """Get next gate after current, or None if on last gate."""
        next_idx = (self.current_gate_idx + 1) % self.total_gates
        return self.gates[next_idx]

    def check_pass(self, current_pos: np.ndarray, prev_pos: np.ndarray) -> bool:
        """
        Check if drone passed through current target gate.

        Args:
            current_pos: Current drone position
            prev_pos: Previous drone position

        Returns:
            True if gate was passed
        """
        if self.current_gate.check_pass(current_pos, prev_pos):
            self.gates_passed += 1
            self.current_gate_idx = (self.current_gate_idx + 1) % self.total_gates
            return True
        return False

    def check_any_collision(
        self, pos: np.ndarray, drone_radius: float = 0.15
    ) -> bool:
        """Check collision with any gate."""
        for gate in self.gates:
            if gate.check_collision(pos, drone_radius):
                return True
        return False

    def get_relative_pose(
        self, drone_pos: np.ndarray, drone_orientation: np.ndarray
    ) -> np.ndarray:
        """
        Get pose of current gate relative to drone.

        Returns:
            pose: [6] array (tx, ty, tz, rx, ry, rz)
                  Translation and rotation from drone to gate
        """
        gate = self.current_gate

        # Get drone rotation matrix
        R_drone = quaternion_to_rotation_matrix(drone_orientation)

        # Translation: gate position in drone frame
        delta_world = gate.position - drone_pos
        translation = R_drone.T @ delta_world

        # Rotation: gate orientation relative to drone
        # Gate only has yaw, extract relative angles
        gate_quat = euler_to_quaternion(np.array([0, 0, gate.yaw]))
        R_gate = quaternion_to_rotation_matrix(gate_quat)
        R_relative = R_drone.T @ R_gate

        # Extract Euler angles from relative rotation
        # Simplified: just compute relative yaw for now
        rx = np.arctan2(R_relative[2, 1], R_relative[2, 2])
        ry = np.arcsin(-np.clip(R_relative[2, 0], -1, 1))
        rz = np.arctan2(R_relative[1, 0], R_relative[0, 0])

        return np.array([*translation, rx, ry, rz])

    def distance_to_current_gate(self, pos: np.ndarray) -> float:
        """Get distance to current target gate center."""
        return self.current_gate.distance_to_center(pos)


# Predefined tracks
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


def create_snake_track(height: float = 2.3) -> list[Gate]:
    """Create a snake-like track with curves and height changes."""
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
        # Return to start area
        Gate(position=np.array([0, 8, height + 0.5]), yaw=np.pi / 4),
    ]
    return gates
