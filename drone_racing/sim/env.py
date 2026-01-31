"""
Gymnasium environment for drone racing simulation.

High-throughput physics-based simulation matching the 150D observation format
used by PerceptionObsBuilderV2 and mHC policy.
"""

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .dynamics import (
    QuadrotorDynamics,
    QuadrotorParams,
    QuadrotorState,
    quaternion_to_euler,
    quaternion_to_rotation_matrix,
    randomize_params,
)
from .gates import (
    Gate,
    GateSystem,
    create_oval_track,
    create_random_track,
    create_snake_track,
    create_straight_track,
)

# Import existing reward function
import sys
import os

# Add parent directory to path if needed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.rewards_v2 import RacingRewardV2

# Observation dimensions (must match perception_v2.py)
POSE_DIM = 6
COVARIANCE_DIM = 6
CORNER_CONF_DIM = 4
VELOCITY_DIM = 6
LATENT_DIM = 128
HYBRID_STATE_DIM = 150

# Observation indices
POSE_START = 0
POSE_END = 6
COVARIANCE_START = 6
COVARIANCE_END = 12
CORNER_CONF_START = 12
CORNER_CONF_END = 16
VELOCITY_START = 16
VELOCITY_END = 22
LATENT_START = 22
LATENT_END = 150


class DroneRacingSimEnv(gym.Env):
    """
    MonoRace-style drone racing simulator.

    Observation: 150D hybrid state matching PerceptionObsBuilderV2:
        [pose(6) | covariance(6) | corner_conf(4) | velocity(6) | latent(128)]

    Action: 4D continuous [-1, 1]:
        [thrust, yaw, pitch, roll]

    Physics runs at 100Hz, control at 50Hz.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        # Track configuration
        track: str = "snake",  # snake, oval, figure8, split_s, random, straight
        random_track_gates: int = 5,
        # Domain randomization
        domain_rand: bool = True,
        # Physics settings
        physics_dt: float = 0.01,  # 100 Hz
        control_dt: float = 0.02,  # 50 Hz
        # Episode settings
        max_steps: int = 2000,  # 40 seconds at 50Hz
        # Spawn settings
        spawn_noise_pos: float = 1.0,  # Position noise [m]
        spawn_noise_yaw: float = 0.3,  # Yaw noise [rad]
        spawn_distance: float = 3.46,  # Start distance from first gate
        # Observation noise (for sim-to-real robustness)
        obs_noise_pose: float = 0.05,
        obs_noise_velocity: float = 0.1,
        obs_noise_dropout: float = 0.05,  # Probability of confidence dropout
        # Camera simulation
        camera_fov: float = 150.0,  # Field of view [degrees] - wide angle FPV
        camera_tilt: float = -30.0,  # Up-tilt angle [degrees] - typical FPV racing
        # Collision settings
        drone_radius: float = 0.15,
        ground_height: float = 0.3,  # Min altitude before crash
        ceiling_height: float = 10.0,  # Max altitude
        arena_radius: float = 50.0,  # Arena boundary
        # Random seed
        seed: Optional[int] = None,
    ):
        super().__init__()

        self.render_mode = render_mode
        self.track_type = track
        self.random_track_gates = random_track_gates
        self.domain_rand = domain_rand
        self.physics_dt = physics_dt
        self.control_dt = control_dt
        self.max_steps = max_steps

        # Spawn settings
        self.spawn_noise_pos = spawn_noise_pos
        self.spawn_noise_yaw = spawn_noise_yaw
        self.spawn_distance = spawn_distance

        # Observation noise
        self.obs_noise_pose = obs_noise_pose
        self.obs_noise_velocity = obs_noise_velocity
        self.obs_noise_dropout = obs_noise_dropout

        # Camera
        self.camera_fov = camera_fov
        self.camera_fov_rad = np.radians(camera_fov)
        self.camera_tilt = camera_tilt
        self.camera_tilt_rad = np.radians(camera_tilt)

        # Collision settings
        self.drone_radius = drone_radius
        self.ground_height = ground_height
        self.ceiling_height = ceiling_height
        self.arena_radius = arena_radius

        # Random number generator
        self._np_random: Optional[np.random.Generator] = None
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        # Spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(HYBRID_STATE_DIM,), dtype=np.float32
        )

        # Initialize components (will be fully setup in reset())
        self.nominal_params = QuadrotorParams()
        self.dynamics: Optional[QuadrotorDynamics] = None
        self.gate_system: Optional[GateSystem] = None
        self.reward_fn = RacingRewardV2()

        # State tracking
        self.current_step = 0
        self.prev_pos: Optional[np.ndarray] = None
        self.last_obs: Optional[np.ndarray] = None
        self.last_corners: Optional[np.ndarray] = None

        # Episode statistics
        self.episode_gates_passed = 0
        self.episode_total_reward = 0.0

        # Renderer (lazy initialization)
        self._renderer = None

    def _get_rng(self) -> np.random.Generator:
        """Get random number generator, creating if needed."""
        if self._np_random is None:
            self._np_random = np.random.default_rng()
        return self._np_random

    def _create_track(self) -> list[Gate]:
        """Create track based on configuration."""
        rng = self._get_rng()

        if self.track_type == "snake":
            return create_snake_track()
        elif self.track_type == "oval":
            return create_oval_track()
        elif self.track_type == "figure8":
            from .gates import create_figure8_track
            return create_figure8_track()
        elif self.track_type == "split_s":
            from .gates import create_split_s_track
            return create_split_s_track()
        elif self.track_type == "random":
            return create_random_track(
                num_gates=self.random_track_gates, rng=rng
            )
        elif self.track_type == "straight":
            return create_straight_track()
        else:
            raise ValueError(f"Unknown track type: {self.track_type}")

    def _get_spawn_state(self) -> QuadrotorState:
        """Get initial drone state near first gate."""
        rng = self._get_rng()
        gate = self.gate_system.current_gate

        # Start behind the first gate, at ground level
        gate_forward = gate.get_forward_vector()
        spawn_pos = gate.position - gate_forward * self.spawn_distance

        # Spawn at ground level (for up-tilt camera to see gate centered)
        spawn_pos[2] = self.ground_height

        # Add XY noise only
        spawn_pos[0] += rng.uniform(-self.spawn_noise_pos, self.spawn_noise_pos)
        spawn_pos[1] += rng.uniform(-self.spawn_noise_pos, self.spawn_noise_pos)

        # Face toward gate with noise
        # Gate yaw=0 faces +Y, but drone yaw=0 faces +X, so add π/2
        target_yaw = gate.yaw + np.pi / 2 + rng.uniform(
            -self.spawn_noise_yaw, self.spawn_noise_yaw
        )

        # Create quaternion from yaw
        from .dynamics import euler_to_quaternion
        orientation = euler_to_quaternion(np.array([0, 0, target_yaw]))

        return QuadrotorState(
            position=spawn_pos,
            velocity=np.zeros(3),
            orientation=orientation,
            angular_velocity=np.zeros(3),
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment to initial state."""
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        rng = self._get_rng()

        # Create track
        gates = self._create_track()
        self.gate_system = GateSystem(gates)

        # Apply domain randomization
        if self.domain_rand:
            params = randomize_params(self.nominal_params, rng)
        else:
            params = self.nominal_params.copy()

        # Create dynamics
        self.dynamics = QuadrotorDynamics(
            params=params,
            dt=self.physics_dt,
            control_dt=self.control_dt,
        )

        # Get spawn state and reset dynamics
        spawn_state = self._get_spawn_state()
        self.dynamics.reset(spawn_state)

        # Reset reward function
        self.reward_fn.reset()

        # Reset tracking
        self.current_step = 0
        self.prev_pos = spawn_state.position.copy()
        self.episode_gates_passed = 0
        self.episode_total_reward = 0.0

        # Get initial observation
        obs, corners = self._build_observation()
        self.last_obs = obs
        self.last_corners = corners

        info = {
            "gates_total": len(gates),
            "domain_rand_active": self.domain_rand,
        }

        return obs, info

    def _project_corners_to_image(
        self,
        drone_pos: np.ndarray,
        drone_ori: np.ndarray,
        gate: Gate,
    ) -> tuple[Optional[np.ndarray], np.ndarray]:
        """
        Project gate corners to simulated camera image plane.

        Returns:
            corners: [4, 2] corners in [-1, 1] or None if not visible
            confidences: [4] per-corner confidence scores
        """
        # Get gate corners in world frame
        corners_world = gate.get_corners_world()  # [4, 3]

        # Get camera transform
        R_drone = quaternion_to_rotation_matrix(drone_ori)
        c, s = np.cos(self.camera_tilt_rad), np.sin(self.camera_tilt_rad)

        # Transform corners to camera frame
        corners_cam = np.zeros((4, 3))
        for i, corner in enumerate(corners_world):
            # World to body frame
            delta = corner - drone_pos
            body_frame = R_drone.T @ delta

            # Body frame: X=forward, Y=right, Z=up
            # Camera frame: X=right, Y=down, Z=forward (depth)
            cam_base = np.array([body_frame[1], -body_frame[2], body_frame[0]])

            # Apply camera tilt (pitch around camera X-axis)
            corners_cam[i] = np.array([
                cam_base[0],
                c * cam_base[1] - s * cam_base[2],
                s * cam_base[1] + c * cam_base[2]
            ])

        # Check visibility (corners must be in front of camera)
        visible = corners_cam[:, 2] > 0.1  # Minimum depth

        if not np.all(visible):
            # Some corners behind camera
            return None, np.zeros(4)

        # Project to normalized image coordinates using pinhole model
        # Assume camera pointing along -Z in body frame (standard forward-facing camera)
        # Actually, let's use +Z as forward (more intuitive for drone)
        # corners_cam[:, 2] is depth (positive = in front)

        # Simple pinhole projection
        fx = fy = 1.0 / np.tan(self.camera_fov_rad / 2)  # Focal length

        corners_2d = np.zeros((4, 2))
        for i in range(4):
            # Project: x_img = fx * X / Z, y_img = fy * Y / Z
            corners_2d[i, 0] = fx * corners_cam[i, 0] / corners_cam[i, 2]
            corners_2d[i, 1] = fy * corners_cam[i, 1] / corners_cam[i, 2]

        # Check if within FOV (normalized coords should be in [-1, 1])
        in_fov = np.all(np.abs(corners_2d) < 1.5, axis=1)  # Allow some margin

        # Compute confidence based on visibility and distance
        confidences = np.zeros(4)
        for i in range(4):
            if in_fov[i]:
                # Confidence decreases with distance and increases when centered
                distance = np.linalg.norm(corners_cam[i])
                center_dist = np.linalg.norm(corners_2d[i])

                # Base confidence from distance (1.0 at 2m, 0.5 at 20m)
                dist_conf = np.clip(1.0 - distance / 40.0, 0.3, 1.0)

                # Reduce confidence near edges
                edge_penalty = np.clip(1.0 - center_dist, 0.5, 1.0)

                confidences[i] = dist_conf * edge_penalty

        if np.sum(confidences) < 0.5:
            return None, confidences

        return corners_2d, confidences

    def _build_observation(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Build 150D observation matching PerceptionObsBuilderV2 format.

        Returns:
            obs: [150] observation vector
            corners: [4, 2] corner positions for reward computation
        """
        rng = self._get_rng()
        state = self.dynamics.state

        # Get relative pose to current gate
        pose = self.gate_system.get_relative_pose(
            state.position, state.orientation
        )

        # Add observation noise
        if self.obs_noise_pose > 0:
            pose += rng.normal(0, self.obs_noise_pose, size=6)

        # Simulated covariance (small constant uncertainty)
        covariance = np.full(6, 0.1, dtype=np.float32)

        # Project corners and get confidence
        corners, corner_conf = self._project_corners_to_image(
            state.position,
            state.orientation,
            self.gate_system.current_gate,
        )

        # Apply confidence dropout
        if self.obs_noise_dropout > 0:
            dropout = rng.random(4) < self.obs_noise_dropout
            corner_conf = corner_conf * (1 - dropout.astype(np.float32))

        # Velocity: world frame linear + body frame angular
        R = quaternion_to_rotation_matrix(state.orientation)
        velocity = np.concatenate([
            state.velocity,  # World frame linear velocity
            state.angular_velocity,  # Body frame angular velocity
        ])

        # Add velocity noise
        if self.obs_noise_velocity > 0:
            velocity += rng.normal(0, self.obs_noise_velocity, size=6)

        # Latent context: zeros (or small noise for robustness)
        latent = rng.normal(0, 0.01, size=LATENT_DIM).astype(np.float32)

        # Build 150D observation
        obs = np.zeros(HYBRID_STATE_DIM, dtype=np.float32)
        obs[POSE_START:POSE_END] = pose.astype(np.float32)
        obs[COVARIANCE_START:COVARIANCE_END] = covariance
        obs[CORNER_CONF_START:CORNER_CONF_END] = corner_conf.astype(np.float32)
        obs[VELOCITY_START:VELOCITY_END] = velocity.astype(np.float32)
        obs[LATENT_START:LATENT_END] = latent

        return obs, corners

    def _check_termination(self) -> tuple[bool, bool, str]:
        """
        Check for episode termination conditions.

        Returns:
            terminated: Episode ended due to success/failure
            truncated: Episode ended due to time limit
            reason: Reason for termination
        """
        state = self.dynamics.state
        pos = state.position

        # Time limit
        if self.current_step >= self.max_steps:
            return False, True, "time_limit"

        # Ground collision
        if pos[2] < self.ground_height:
            return True, False, "ground_collision"

        # Ceiling collision
        if pos[2] > self.ceiling_height:
            return True, False, "ceiling_collision"

        # Arena boundary
        if np.linalg.norm(pos[:2]) > self.arena_radius:
            return True, False, "out_of_bounds"

        # Gate collision
        if self.gate_system.check_any_collision(pos, self.drone_radius):
            return True, False, "gate_collision"

        # Extreme orientation (upside down)
        euler = quaternion_to_euler(state.orientation)
        if abs(euler[0]) > np.pi * 0.8 or abs(euler[1]) > np.pi * 0.8:
            return True, False, "flipped"

        return False, False, ""

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Take a step in the environment.

        Args:
            action: [4] action in [-1, 1]

        Returns:
            obs: [150] observation
            reward: Scalar reward
            terminated: Episode ended
            truncated: Episode truncated
            info: Additional information
        """
        assert self.dynamics is not None, "Must call reset() first"

        # Clip action to valid range
        action = np.clip(action, -1, 1).astype(np.float32)

        # Store previous position for gate pass detection
        prev_pos = self.dynamics.state.position.copy()

        # Step physics
        self.dynamics.step(action)
        self.current_step += 1

        # Check gate pass
        gate_passed = self.gate_system.check_pass(
            self.dynamics.state.position, prev_pos
        )
        if gate_passed:
            self.episode_gates_passed += 1

        # Check termination
        terminated, truncated, term_reason = self._check_termination()
        is_crashed = terminated and term_reason not in ["", "time_limit"]

        # Build observation
        obs, corners = self._build_observation()
        self.last_obs = obs
        self.last_corners = corners

        # Compute reward using existing RacingRewardV2
        reward, reward_info = self.reward_fn.compute(
            obs=obs,
            action=action,
            corners=corners,
            is_crashed=is_crashed,
        )

        # Add gate pass bonus (in addition to RacingRewardV2's detection)
        # RacingRewardV2 detects gate pass via pose, but we also use physics-based detection
        if gate_passed and reward_info.get("gate", 0) == 0:
            reward += self.reward_fn.gate_reward
            reward_info["gate"] = self.reward_fn.gate_reward

        self.episode_total_reward += reward
        self.prev_pos = prev_pos

        # Build info dict
        info = {
            "reward_components": reward_info,
            "gates_passed": self.episode_gates_passed,
            "gates_total": self.gate_system.total_gates,
            "current_gate": self.gate_system.current_gate_idx,
            "position": self.dynamics.state.position.copy(),
            "velocity": self.dynamics.state.velocity.copy(),
            "speed": float(np.linalg.norm(self.dynamics.state.velocity)),
            "step": self.current_step,
        }

        if terminated or truncated:
            info["episode"] = {
                "gates_passed": self.episode_gates_passed,
                "total_reward": self.episode_total_reward,
                "length": self.current_step,
                "termination_reason": term_reason,
            }

        # Auto-render for rgb_array mode (for SubprocVecEnv visualization)
        if self.render_mode == "rgb_array":
            info["rgb_frame"] = self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        """Render the environment."""
        if self.render_mode is None:
            return None

        if self._renderer is None:
            from .renderer import DroneRacingSimRenderer
            self._renderer = DroneRacingSimRenderer(
                render_mode=self.render_mode,
                camera_fov=self.camera_fov,
                camera_tilt=self.camera_tilt,
            )

        return self._renderer.render(
            state=self.dynamics.state if self.dynamics else None,
            gates=self.gate_system.gates if self.gate_system else [],
            current_gate_idx=self.gate_system.current_gate_idx if self.gate_system else 0,
        )

    def close(self):
        """Clean up resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def set_curriculum_stage(self, stage: int) -> None:
        """
        Set curriculum stage for reward function.

        Stage 1: 10 m/s, hinge=0.75
        Stage 2: 15 m/s, hinge=0.85
        Stage 3: 20 m/s, hinge=0.90
        Stage 4: No cap, hinge=0.95
        """
        stages = {
            1: (10.0, 0.75),
            2: (15.0, 0.85),
            3: (20.0, 0.90),
            4: (None, 0.95),
        }

        if stage not in stages:
            raise ValueError(f"Invalid stage {stage}, must be 1-4")

        velocity_max, hinge_threshold = stages[stage]
        self.reward_fn.set_curriculum_params(
            velocity_max=velocity_max,
            hinge_threshold=hinge_threshold,
        )
        self.reward_fn.curriculum_stage = stage


def make_vec_env(
    n_envs: int = 8,
    seed: Optional[int] = None,
    **env_kwargs,
) -> gym.vector.VectorEnv:
    """
    Create vectorized environments for parallel training.

    Args:
        n_envs: Number of parallel environments
        seed: Random seed (each env gets seed + i)
        **env_kwargs: Arguments passed to DroneRacingSimEnv

    Returns:
        Vectorized environment
    """
    def make_env(i: int):
        def _init():
            env_seed = seed + i if seed is not None else None
            return DroneRacingSimEnv(seed=env_seed, **env_kwargs)
        return _init

    return gym.vector.AsyncVectorEnv([make_env(i) for i in range(n_envs)])
