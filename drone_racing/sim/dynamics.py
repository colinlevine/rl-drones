"""
Quadrotor dynamics model following MonoRace (SOTA 2025).

State-based physics simulation for high-throughput RL training.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class QuadrotorParams:
    """Physical parameters of the quadrotor."""

    # Mass and inertia
    mass: float = 0.5  # kg
    J: np.ndarray = field(
        default_factory=lambda: np.array([0.0023, 0.0023, 0.004])
    )  # Inertia tensor diagonal [kg*m^2]

    # Drag coefficients (body frame)
    k_drag: np.ndarray = field(
        default_factory=lambda: np.array([0.1, 0.1, 0.2])
    )  # [k_x, k_y, k_z]

    # Motor parameters
    arm_length: float = 0.1  # Distance from CoM to motor [m]
    k_thrust: float = 1.0e-5  # Thrust coefficient
    k_torque: float = 1.0e-7  # Torque coefficient
    motor_tau: float = 0.02  # Motor time constant [s]
    motor_omega_min: float = 100.0  # Min motor speed [rad/s]
    motor_omega_max: float = 2000.0  # Max motor speed [rad/s]
    motor_nonlinearity: float = 0.5  # k in motor response model

    # Rotor inertia (for gyroscopic effects)
    J_rotor: float = 1.0e-5  # kg*m^2

    # Center of mass offset (for domain randomization)
    com_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))

    # Control latency (for domain randomization)
    latency_steps: int = 0  # Control delay in physics steps

    # Gravity
    g: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))

    # Max thrust-to-weight ratio
    max_thrust_ratio: float = 3.0

    def copy(self) -> "QuadrotorParams":
        """Create a copy of the parameters."""
        return QuadrotorParams(
            mass=self.mass,
            J=self.J.copy(),
            k_drag=self.k_drag.copy(),
            arm_length=self.arm_length,
            k_thrust=self.k_thrust,
            k_torque=self.k_torque,
            motor_tau=self.motor_tau,
            motor_omega_min=self.motor_omega_min,
            motor_omega_max=self.motor_omega_max,
            motor_nonlinearity=self.motor_nonlinearity,
            J_rotor=self.J_rotor,
            com_offset=self.com_offset.copy(),
            latency_steps=self.latency_steps,
            g=self.g.copy(),
            max_thrust_ratio=self.max_thrust_ratio,
        )


@dataclass
class QuadrotorState:
    """13D state vector for quadrotor."""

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

    def copy(self) -> "QuadrotorState":
        """Create a copy of the state."""
        return QuadrotorState(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            orientation=self.orientation.copy(),
            angular_velocity=self.angular_velocity.copy(),
        )

    def to_array(self) -> np.ndarray:
        """Convert to 13D array."""
        return np.concatenate(
            [self.position, self.velocity, self.orientation, self.angular_velocity]
        )

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "QuadrotorState":
        """Create from 13D array."""
        return cls(
            position=arr[0:3].copy(),
            velocity=arr[3:6].copy(),
            orientation=arr[6:10].copy(),
            angular_velocity=arr[10:13].copy(),
        )


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions (w, x, y, z format)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2],
        ]
    )


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quaternion_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert quaternion to Euler angles (roll, pitch, yaw)."""
    w, x, y, z = q

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.sign(sinp) * np.pi / 2
    else:
        pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw])


def euler_to_quaternion(euler: np.ndarray) -> np.ndarray:
    """Convert Euler angles (roll, pitch, yaw) to quaternion (w, x, y, z)."""
    roll, pitch, yaw = euler

    cr = np.cos(roll / 2)
    sr = np.sin(roll / 2)
    cp = np.cos(pitch / 2)
    sp = np.sin(pitch / 2)
    cy = np.cos(yaw / 2)
    sy = np.sin(yaw / 2)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return np.array([w, x, y, z])


class QuadrotorDynamics:
    """
    Quadrotor dynamics simulation following MonoRace equations.

    Physics at 100 Hz, control at 50 Hz (every 2 physics steps).
    """

    def __init__(
        self,
        params: Optional[QuadrotorParams] = None,
        dt: float = 0.01,  # 100 Hz physics
        control_dt: float = 0.02,  # 50 Hz control
    ):
        self.params = params if params is not None else QuadrotorParams()
        self.dt = dt
        self.control_dt = control_dt
        self.physics_per_control = int(control_dt / dt)

        # Motor state (for time constant simulation)
        self.motor_speeds = np.zeros(4)  # Current motor speeds

        # Action buffer for latency simulation
        self.action_buffer: list = []

        # Mixing matrix for X-configuration quadrotor
        # Motor layout:   3   1     (front right, back right)
        #                  \ /
        #                  / \
        #                 2   4     (front left, back left)
        # Columns: [thrust, roll, pitch, yaw]
        self.mixing = np.array(
            [
                [1, -1, 1, -1],  # Motor 1 (front right, CW)
                [1, 1, 1, 1],  # Motor 2 (front left, CCW)
                [1, -1, -1, 1],  # Motor 3 (back right, CCW)
                [1, 1, -1, -1],  # Motor 4 (back left, CW)
            ]
        )

    def reset(self, state: Optional[QuadrotorState] = None) -> QuadrotorState:
        """Reset to initial state."""
        if state is not None:
            self.state = state.copy()
        else:
            self.state = QuadrotorState()
        self.motor_speeds = np.zeros(4)
        self.action_buffer = []
        return self.state.copy()

    def action_to_motor_commands(self, action: np.ndarray) -> np.ndarray:
        """
        Convert 4D action [-1, 1] to motor commands.

        Action format: [thrust, yaw, pitch, roll]
            thrust: +1=max thrust (up), -1=no thrust (fall)
            yaw: -1=left, +1=right
            pitch: -1=forward, +1=backward
            roll: -1=left, +1=right
        """
        # Map action to motor speeds via mixing matrix
        # Thrust: +1 = max thrust, -1 = zero thrust
        thrust_cmd = (action[0] + 1) / 2  # Map [-1, 1] to [0, 1]

        # Attitude actions: [-1, 1] differential commands
        yaw_cmd = action[1] * 0.5  # Scale down for stability
        pitch_cmd = action[2] * 0.5
        roll_cmd = action[3] * 0.5

        cmd = np.array([thrust_cmd, roll_cmd, pitch_cmd, yaw_cmd])
        motor_cmds = self.mixing @ cmd

        # Clip to valid range
        return np.clip(motor_cmds, 0, 1)

    def motor_response(self, cmd: float, current: float) -> float:
        """
        Simulate motor response with time constant and nonlinearity.

        MonoRace motor model:
        ω = (ω_max - ω_min) * √(k*u² + (1-k)*u) + ω_min
        """
        p = self.params
        k = p.motor_nonlinearity

        # Target speed from command
        nonlinear_cmd = np.sqrt(k * cmd**2 + (1 - k) * cmd)
        target = (p.motor_omega_max - p.motor_omega_min) * nonlinear_cmd + p.motor_omega_min

        # First-order response
        alpha = self.dt / p.motor_tau
        return current + alpha * (target - current)

    def compute_forces_torques(
        self, state: QuadrotorState, motor_speeds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute forces and torques from motor speeds.

        Returns:
            force: [3] force in body frame
            torque: [3] torque in body frame
        """
        p = self.params

        # Thrust from each motor
        thrusts = p.k_thrust * motor_speeds**2
        total_thrust = np.sum(thrusts)

        # Torques from thrust differentials
        # Roll: motors 2,4 vs 1,3
        tau_roll = p.arm_length * (
            (thrusts[1] + thrusts[3]) - (thrusts[0] + thrusts[2])
        )
        # Pitch: motors 1,2 vs 3,4
        tau_pitch = p.arm_length * (
            (thrusts[0] + thrusts[1]) - (thrusts[2] + thrusts[3])
        )
        # Yaw: from motor reaction torques
        tau_yaw = p.k_torque * (
            (motor_speeds[0] ** 2 + motor_speeds[3] ** 2)  # CW
            - (motor_speeds[1] ** 2 + motor_speeds[2] ** 2)  # CCW
        )

        # Force in body frame (thrust along z-axis)
        force_body = np.array([0.0, 0.0, total_thrust])

        # Torque in body frame
        torque = np.array([tau_roll, tau_pitch, tau_yaw])

        return force_body, torque

    def compute_drag(self, state: QuadrotorState) -> np.ndarray:
        """Compute drag force in body frame."""
        p = self.params
        R = quaternion_to_rotation_matrix(state.orientation)

        # Transform velocity to body frame
        v_body = R.T @ state.velocity

        # Drag force (quadratic in z, linear in x,y)
        drag = np.array(
            [
                -p.k_drag[0] * v_body[0],
                -p.k_drag[1] * v_body[1],
                -p.k_drag[2] * v_body[2] * abs(v_body[2]),
            ]
        )

        return drag

    def compute_gyroscopic_torque(
        self, state: QuadrotorState, motor_speeds: np.ndarray
    ) -> np.ndarray:
        """Compute gyroscopic coupling torque from spinning rotors."""
        p = self.params

        # Net rotor angular velocity (CCW positive)
        # Motors 1,4 are CW, motors 2,3 are CCW
        omega_rotor = (motor_speeds[1] + motor_speeds[2]) - (
            motor_speeds[0] + motor_speeds[3]
        )

        # Gyroscopic torque: J_rotor * Ω_rotor × ω_body
        omega = state.angular_velocity
        tau_gyro = p.J_rotor * omega_rotor * np.array([-omega[1], omega[0], 0])

        return tau_gyro

    def step_physics(self, state: QuadrotorState, action: np.ndarray) -> QuadrotorState:
        """
        Advance physics by one timestep (dt).

        Implements Forward Euler integration.
        """
        p = self.params

        # Apply latency if configured
        if p.latency_steps > 0:
            self.action_buffer.append(action.copy())
            if len(self.action_buffer) > p.latency_steps:
                action = self.action_buffer.pop(0)
            else:
                action = np.zeros(4)  # No action until buffer fills

        # Convert action to motor commands
        motor_cmds = self.action_to_motor_commands(action)

        # Update motor speeds with time constant
        for i in range(4):
            self.motor_speeds[i] = self.motor_response(
                motor_cmds[i], self.motor_speeds[i]
            )

        # Compute forces and torques
        force_body, torque = self.compute_forces_torques(state, self.motor_speeds)

        # Add drag
        drag = self.compute_drag(state)
        force_body += drag

        # Add gyroscopic effects
        tau_gyro = self.compute_gyroscopic_torque(state, self.motor_speeds)
        torque -= tau_gyro

        # Transform force to world frame
        R = quaternion_to_rotation_matrix(state.orientation)
        force_world = R @ force_body

        # --- Integration ---

        # Position: ṗ = v
        new_position = state.position + self.dt * state.velocity

        # Velocity: v̇ = F/m + g
        acceleration = force_world / p.mass + p.g
        new_velocity = state.velocity + self.dt * acceleration

        # Orientation: q̇ = 0.5 * q ⊗ [0, ω]
        omega_quat = np.array([0, *state.angular_velocity])
        q_dot = 0.5 * quaternion_multiply(state.orientation, omega_quat)
        new_orientation = state.orientation + self.dt * q_dot
        new_orientation = new_orientation / np.linalg.norm(new_orientation)  # Normalize

        # Angular velocity: ω̇ = J⁻¹ @ (τ - ω × (J @ ω))
        J = p.J
        omega = state.angular_velocity
        coriolis = np.cross(omega, J * omega)
        angular_accel = (torque - coriolis) / J
        new_angular_velocity = omega + self.dt * angular_accel

        return QuadrotorState(
            position=new_position,
            velocity=new_velocity,
            orientation=new_orientation,
            angular_velocity=new_angular_velocity,
        )

    def step(self, action: np.ndarray) -> QuadrotorState:
        """
        Advance simulation by one control step (control_dt).

        Runs multiple physics steps internally.
        """
        for _ in range(self.physics_per_control):
            self.state = self.step_physics(self.state, action)

        # Clamp position to reasonable bounds
        self.state.position = np.clip(self.state.position, -100, 100)

        # Clamp velocity to prevent overflow
        self.state.velocity = np.clip(self.state.velocity, -50, 50)
        speed = np.linalg.norm(self.state.velocity)
        if speed > 30:  # 30 m/s max speed
            self.state.velocity = self.state.velocity * 30 / speed

        # Clamp angular velocity to prevent instability
        self.state.angular_velocity = np.clip(self.state.angular_velocity, -20, 20)

        return self.state.copy()

    def get_body_velocity(self) -> np.ndarray:
        """Get velocity in body frame."""
        R = quaternion_to_rotation_matrix(self.state.orientation)
        return R.T @ self.state.velocity


def randomize_params(
    nominal: QuadrotorParams, rng: np.random.Generator
) -> QuadrotorParams:
    """
    Apply domain randomization to quadrotor parameters.

    Returns a new QuadrotorParams with randomized values.
    """
    p = nominal.copy()

    # Mass: ±20%
    p.mass *= 1 + rng.uniform(-0.2, 0.2)

    # Inertia: ±40%
    p.J *= 1 + rng.uniform(-0.4, 0.4, size=3)

    # Drag: ±50% for x,y, ±40% for z
    p.k_drag[0] *= 1 + rng.uniform(-0.5, 0.5)
    p.k_drag[1] *= 1 + rng.uniform(-0.5, 0.5)
    p.k_drag[2] *= 1 + rng.uniform(-0.4, 0.4)

    # Motor thrust/torque coefficients: ±30%
    p.k_thrust *= 1 + rng.uniform(-0.3, 0.3)
    p.k_torque *= 1 + rng.uniform(-0.3, 0.3)

    # Motor time constant: ±50%
    p.motor_tau *= 1 + rng.uniform(-0.5, 0.5)

    # COM offset: ±2cm
    p.com_offset = rng.uniform(-0.02, 0.02, size=3)

    # Latency: 0-20ms (0-2 physics steps at 100Hz)
    p.latency_steps = rng.integers(0, 3)

    return p
