"""
Batched GPU quadrotor dynamics using PyTorch.

Vectorized physics simulation for high-throughput RL training.
All operations are batched over num_envs for GPU parallelism.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class QuadrotorState:
    """13D state vector for quadrotor (numpy, for rendering/debugging)."""

    # Position (world frame) [m]
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # Velocity (world frame) [m/s]
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # Orientation (quaternion: w, x, y, z)
    orientation: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0])
    )
    # Angular velocity (body frame) [rad/s]
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))


class QuadrotorParamsTorch:
    """Physical parameters of the quadrotor (GPU tensors)."""

    def __init__(
        self,
        num_envs: int = 1,
        device: torch.device = torch.device("cuda"),
        # Mass and inertia
        mass: float = 0.5,
        J: tuple[float, float, float] = (0.0023, 0.0023, 0.004),
        # Drag coefficients
        k_drag: tuple[float, float, float] = (0.1, 0.1, 0.2),
        # Motor parameters
        arm_length: float = 0.1,
        k_thrust: float = 1.0e-5,
        k_torque: float = 1.0e-7,
        motor_tau: float = 0.02,
        motor_omega_min: float = 100.0,
        motor_omega_max: float = 2000.0,
        motor_nonlinearity: float = 0.5,
        # Rotor inertia
        J_rotor: float = 1.0e-5,
        # Gravity
        g: float = -9.81,
        # Max thrust ratio
        max_thrust_ratio: float = 3.0,
    ):
        self.num_envs = num_envs
        self.device = device

        # Scalars as tensors for GPU ops
        self.mass = torch.tensor(mass, device=device, dtype=torch.float32)
        self.J = torch.tensor(J, device=device, dtype=torch.float32)  # [3]
        self.k_drag = torch.tensor(k_drag, device=device, dtype=torch.float32)  # [3]
        self.arm_length = torch.tensor(arm_length, device=device, dtype=torch.float32)
        self.k_thrust = torch.tensor(k_thrust, device=device, dtype=torch.float32)
        self.k_torque = torch.tensor(k_torque, device=device, dtype=torch.float32)
        self.motor_tau = torch.tensor(motor_tau, device=device, dtype=torch.float32)
        self.motor_omega_min = torch.tensor(motor_omega_min, device=device, dtype=torch.float32)
        self.motor_omega_max = torch.tensor(motor_omega_max, device=device, dtype=torch.float32)
        self.motor_nonlinearity = torch.tensor(motor_nonlinearity, device=device, dtype=torch.float32)
        self.J_rotor = torch.tensor(J_rotor, device=device, dtype=torch.float32)
        self.g = torch.tensor([0.0, 0.0, g], device=device, dtype=torch.float32)  # [3]
        self.max_thrust_ratio = max_thrust_ratio


def quaternion_multiply_batch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two batches of quaternions (w, x, y, z format).

    Args:
        q1: [batch, 4] first quaternion
        q2: [batch, 4] second quaternion

    Returns:
        [batch, 4] product quaternion
    """
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)

    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def quaternion_to_rotation_matrix_batch(q: torch.Tensor) -> torch.Tensor:
    """Convert batched quaternions to rotation matrices (branchless).

    Args:
        q: [batch, 4] quaternions (w, x, y, z format)

    Returns:
        [batch, 3, 3] rotation matrices
    """
    # Normalize quaternion
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)

    # Precompute products
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    # Build rotation matrix
    batch_size = q.shape[0]
    R = torch.zeros(batch_size, 3, 3, device=q.device, dtype=q.dtype)

    R[:, 0, 0] = 1 - 2 * (yy + zz)
    R[:, 0, 1] = 2 * (xy - wz)
    R[:, 0, 2] = 2 * (xz + wy)
    R[:, 1, 0] = 2 * (xy + wz)
    R[:, 1, 1] = 1 - 2 * (xx + zz)
    R[:, 1, 2] = 2 * (yz - wx)
    R[:, 2, 0] = 2 * (xz - wy)
    R[:, 2, 1] = 2 * (yz + wx)
    R[:, 2, 2] = 1 - 2 * (xx + yy)

    return R


def quaternion_to_euler_batch(q: torch.Tensor) -> torch.Tensor:
    """Convert batched quaternions to Euler angles (roll, pitch, yaw).

    Args:
        q: [batch, 4] quaternions (w, x, y, z format)

    Returns:
        [batch, 3] euler angles (roll, pitch, yaw)
    """
    w, x, y, z = q.unbind(-1)

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation) - branchless with clamp
    sinp = 2 * (w * y - z * x)
    sinp = torch.clamp(sinp, -1.0, 1.0)
    pitch = torch.asin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    return torch.stack([roll, pitch, yaw], dim=-1)


def euler_to_quaternion_batch(euler: torch.Tensor) -> torch.Tensor:
    """Convert batched Euler angles to quaternions.

    Args:
        euler: [batch, 3] euler angles (roll, pitch, yaw)

    Returns:
        [batch, 4] quaternions (w, x, y, z format)
    """
    roll, pitch, yaw = euler.unbind(-1)

    cr = torch.cos(roll / 2)
    sr = torch.sin(roll / 2)
    cp = torch.cos(pitch / 2)
    sp = torch.sin(pitch / 2)
    cy = torch.cos(yaw / 2)
    sy = torch.sin(yaw / 2)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return torch.stack([w, x, y, z], dim=-1)


class QuadrotorDynamicsTorch:
    """
    Batched quadrotor dynamics simulation on GPU.

    State: [batch, 13] = [position(3), velocity(3), orientation(4), angular_velocity(3)]
    All operations are vectorized over batch dimension.
    """

    def __init__(
        self,
        num_envs: int = 256,
        device: str = "cuda",
        params: Optional[QuadrotorParamsTorch] = None,
        dt: float = 0.01,  # 100 Hz physics
        control_dt: float = 0.02,  # 50 Hz control
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dt = dt
        self.control_dt = control_dt
        self.physics_per_control = int(control_dt / dt)

        # Parameters (shared across all envs by default)
        if params is None:
            params = QuadrotorParamsTorch(num_envs=num_envs, device=self.device)
        self.params = params

        # State tensors [batch, ...]
        self.position = torch.zeros(num_envs, 3, device=self.device, dtype=torch.float32)
        self.velocity = torch.zeros(num_envs, 3, device=self.device, dtype=torch.float32)
        self.orientation = torch.zeros(num_envs, 4, device=self.device, dtype=torch.float32)
        self.orientation[:, 0] = 1.0  # w=1 for identity quaternion
        self.angular_velocity = torch.zeros(num_envs, 3, device=self.device, dtype=torch.float32)

        # Motor state [batch, 4]
        self.motor_speeds = torch.zeros(num_envs, 4, device=self.device, dtype=torch.float32)

        # Mixing matrix for X-configuration quadrotor [4, 4]
        # Columns: [thrust, roll, pitch, yaw]
        self.mixing = torch.tensor([
            [1, -1,  1, -1],  # Motor 1 (front right, CW)
            [1,  1,  1,  1],  # Motor 2 (front left, CCW)
            [1, -1, -1,  1],  # Motor 3 (back right, CCW)
            [1,  1, -1, -1],  # Motor 4 (back left, CW)
        ], device=self.device, dtype=torch.float32)

    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
        position: Optional[torch.Tensor] = None,
        velocity: Optional[torch.Tensor] = None,
        orientation: Optional[torch.Tensor] = None,
        angular_velocity: Optional[torch.Tensor] = None,
    ):
        """Reset specified environments (or all if env_ids is None).

        Args:
            env_ids: [N] indices of envs to reset, or None for all
            position: [N, 3] initial positions
            velocity: [N, 3] initial velocities
            orientation: [N, 4] initial orientations (quaternion)
            angular_velocity: [N, 3] initial angular velocities
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        n = len(env_ids)

        if position is not None:
            self.position[env_ids] = position
        else:
            self.position[env_ids] = 0.0

        if velocity is not None:
            self.velocity[env_ids] = velocity
        else:
            self.velocity[env_ids] = 0.0

        if orientation is not None:
            self.orientation[env_ids] = orientation
        else:
            self.orientation[env_ids] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        if angular_velocity is not None:
            self.angular_velocity[env_ids] = angular_velocity
        else:
            self.angular_velocity[env_ids] = 0.0

        # Reset motor speeds
        self.motor_speeds[env_ids] = 0.0

    def get_state(self) -> torch.Tensor:
        """Get full state as [batch, 13] tensor."""
        return torch.cat([
            self.position,           # [batch, 3]
            self.velocity,           # [batch, 3]
            self.orientation,        # [batch, 4]
            self.angular_velocity,   # [batch, 3]
        ], dim=-1)

    def set_state(self, state: torch.Tensor):
        """Set state from [batch, 13] tensor."""
        self.position = state[:, 0:3].clone()
        self.velocity = state[:, 3:6].clone()
        self.orientation = state[:, 6:10].clone()
        self.angular_velocity = state[:, 10:13].clone()

    def action_to_motor_commands(self, action: torch.Tensor) -> torch.Tensor:
        """Convert [batch, 4] action [-1, 1] to motor commands [batch, 4].

        Action format: [thrust, yaw, pitch, roll]
        """
        # Map thrust from [-1, 1] to [0, 1]
        thrust_cmd = (action[:, 0:1] + 1) / 2  # [batch, 1]

        # Attitude actions scaled for stability
        yaw_cmd = action[:, 1:2] * 0.5
        pitch_cmd = action[:, 2:3] * 0.5
        roll_cmd = action[:, 3:4] * 0.5

        # Stack commands [batch, 4]
        cmd = torch.cat([thrust_cmd, roll_cmd, pitch_cmd, yaw_cmd], dim=-1)

        # Apply mixing matrix: [batch, 4] @ [4, 4].T = [batch, 4]
        motor_cmds = cmd @ self.mixing.T

        # Clip to valid range
        return torch.clamp(motor_cmds, 0.0, 1.0)

    def motor_response(self, cmd: torch.Tensor) -> torch.Tensor:
        """Simulate motor response with time constant and nonlinearity.

        Args:
            cmd: [batch, 4] motor commands in [0, 1]

        Returns:
            [batch, 4] updated motor speeds
        """
        p = self.params
        k = p.motor_nonlinearity

        # Nonlinear motor response (vectorized)
        nonlinear_cmd = torch.sqrt(k * cmd**2 + (1 - k) * cmd)
        target = (p.motor_omega_max - p.motor_omega_min) * nonlinear_cmd + p.motor_omega_min

        # First-order response (single tensor op for all motors)
        alpha = self.dt / p.motor_tau
        return self.motor_speeds + alpha * (target - self.motor_speeds)

    def compute_forces_torques(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute forces and torques from motor speeds.

        Returns:
            force_body: [batch, 3] force in body frame
            torque: [batch, 3] torque in body frame
        """
        p = self.params
        motor_speeds = self.motor_speeds  # [batch, 4]

        # Thrust from each motor [batch, 4]
        thrusts = p.k_thrust * motor_speeds**2
        total_thrust = thrusts.sum(dim=-1, keepdim=True)  # [batch, 1]

        # Roll: motors 2,4 vs 1,3
        tau_roll = p.arm_length * (
            (thrusts[:, 1] + thrusts[:, 3]) - (thrusts[:, 0] + thrusts[:, 2])
        )

        # Pitch: motors 1,2 vs 3,4
        tau_pitch = p.arm_length * (
            (thrusts[:, 0] + thrusts[:, 1]) - (thrusts[:, 2] + thrusts[:, 3])
        )

        # Yaw: from motor reaction torques
        tau_yaw = p.k_torque * (
            (motor_speeds[:, 0]**2 + motor_speeds[:, 3]**2)  # CW
            - (motor_speeds[:, 1]**2 + motor_speeds[:, 2]**2)  # CCW
        )

        # Force in body frame (thrust along z-axis) [batch, 3]
        force_body = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        force_body[:, 2] = total_thrust.squeeze(-1)

        # Torque in body frame [batch, 3]
        torque = torch.stack([tau_roll, tau_pitch, tau_yaw], dim=-1)

        return force_body, torque

    def compute_drag(self) -> torch.Tensor:
        """Compute drag force in body frame.

        Returns:
            [batch, 3] drag force in body frame
        """
        p = self.params

        # Get rotation matrices [batch, 3, 3]
        R = quaternion_to_rotation_matrix_batch(self.orientation)

        # Transform velocity to body frame: R.T @ velocity
        # v_body[i] = R[i].T @ velocity[i]
        v_body = torch.einsum('bij,bj->bi', R.transpose(-1, -2), self.velocity)

        # Drag force (quadratic in z, linear in x,y)
        drag = torch.zeros_like(v_body)
        drag[:, 0] = -p.k_drag[0] * v_body[:, 0]
        drag[:, 1] = -p.k_drag[1] * v_body[:, 1]
        drag[:, 2] = -p.k_drag[2] * v_body[:, 2] * torch.abs(v_body[:, 2])

        return drag

    def compute_gyroscopic_torque(self) -> torch.Tensor:
        """Compute gyroscopic coupling torque from spinning rotors.

        Returns:
            [batch, 3] gyroscopic torque in body frame
        """
        p = self.params
        motor_speeds = self.motor_speeds

        # Net rotor angular velocity (CCW positive)
        omega_rotor = (motor_speeds[:, 1] + motor_speeds[:, 2]) - (
            motor_speeds[:, 0] + motor_speeds[:, 3]
        )

        # Gyroscopic torque: J_rotor * omega_rotor * [-omega_y, omega_x, 0]
        omega = self.angular_velocity
        tau_gyro = p.J_rotor * omega_rotor.unsqueeze(-1) * torch.stack([
            -omega[:, 1],
            omega[:, 0],
            torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
        ], dim=-1)

        return tau_gyro

    def step_physics(self, action: torch.Tensor):
        """Advance physics by one timestep (dt).

        Args:
            action: [batch, 4] actions in [-1, 1]
        """
        p = self.params

        # Convert action to motor commands
        motor_cmds = self.action_to_motor_commands(action)

        # Update motor speeds with time constant
        self.motor_speeds = self.motor_response(motor_cmds)

        # Compute forces and torques
        force_body, torque = self.compute_forces_torques()

        # Add drag
        drag = self.compute_drag()
        force_body = force_body + drag

        # Add gyroscopic effects
        tau_gyro = self.compute_gyroscopic_torque()
        torque = torque - tau_gyro

        # Transform force to world frame
        R = quaternion_to_rotation_matrix_batch(self.orientation)
        force_world = torch.einsum('bij,bj->bi', R, force_body)

        # --- Integration ---

        # Position: p_new = p + dt * v
        self.position = self.position + self.dt * self.velocity

        # Velocity: v_new = v + dt * (F/m + g)
        acceleration = force_world / p.mass + p.g
        self.velocity = self.velocity + self.dt * acceleration

        # Orientation: q_new = q + dt * 0.5 * q * [0, omega]
        # omega_quat = [0, omega_x, omega_y, omega_z]
        omega_quat = torch.cat([
            torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float32),
            self.angular_velocity,
        ], dim=-1)
        q_dot = 0.5 * quaternion_multiply_batch(self.orientation, omega_quat)
        self.orientation = self.orientation + self.dt * q_dot
        self.orientation = F.normalize(self.orientation, dim=-1)

        # Angular velocity: omega_new = omega + dt * J^-1 @ (tau - omega x (J @ omega))
        J = p.J  # [3]
        omega = self.angular_velocity
        J_omega = J * omega  # Element-wise [batch, 3]
        coriolis = torch.linalg.cross(omega, J_omega)
        angular_accel = (torque - coriolis) / J
        self.angular_velocity = omega + self.dt * angular_accel

    def step(self, action: torch.Tensor):
        """Advance simulation by one control step (control_dt).

        Args:
            action: [batch, 4] actions in [-1, 1]
        """
        for _ in range(self.physics_per_control):
            self.step_physics(action)

        # Clamp position to reasonable bounds
        self.position = torch.clamp(self.position, -100, 100)

        # Clamp velocity magnitude to 30 m/s
        speed = torch.norm(self.velocity, dim=-1, keepdim=True)
        mask = speed > 30
        self.velocity = torch.where(
            mask,
            self.velocity * 30 / (speed + 1e-8),
            self.velocity,
        )

        # Clamp angular velocity
        self.angular_velocity = torch.clamp(self.angular_velocity, -20, 20)

    def get_body_velocity(self) -> torch.Tensor:
        """Get velocity in body frame.

        Returns:
            [batch, 3] velocity in body frame
        """
        R = quaternion_to_rotation_matrix_batch(self.orientation)
        return torch.einsum('bij,bj->bi', R.transpose(-1, -2), self.velocity)
