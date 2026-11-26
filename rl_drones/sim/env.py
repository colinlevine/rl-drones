"""
GPU-batched Gymnasium environment for drone racing simulation.

Provides VectorEnv-compatible interface with all physics computed on GPU.
"""

from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv

from .dynamics import (
    QuadrotorDynamicsTorch,
    QuadrotorParamsTorch,
    quaternion_to_euler_batch,
    quaternion_to_rotation_matrix_batch,
    euler_to_quaternion_batch,
)
from .gates import (
    Gate,
    GateSystemTorch,
    create_oval_track,
    create_random_track,
    create_circle_track,
    create_straight_track,
)

# Observation dimensions (must match perception_v2.py)
POSE_DIM = 6
COVARIANCE_DIM = 6
CORNER_CONF_DIM = 4
VELOCITY_DIM = 6
LATENT_DIM = 128
HYBRID_STATE_DIM = 150


class DroneRacingSimEnvTorch:
    """
    GPU-batched drone racing environment.

    All physics computed on GPU, returns numpy arrays for SB3 compatibility.

    Implements the gymnasium VectorEnv-like interface:
    - step(actions) -> obs, rewards, terminateds, truncateds, infos
    - reset() -> obs, infos
    """

    def __init__(
        self,
        num_envs: int = 256,
        device: str = "cuda",
        # Track configuration
        track: str = "circle",
        random_track_gates: int = 5,
        # Domain randomization (not implemented for GPU version yet)
        domain_rand: bool = False,
        # Physics settings
        physics_dt: float = 0.01,
        control_dt: float = 0.02,
        # Episode settings
        max_steps: int = 2000,
        # Spawn settings
        spawn_noise_pos: float = 1.0,
        spawn_noise_yaw: float = 0.3,
        spawn_distance: float = 3.46,
        # Observation noise
        obs_noise_pose: float = 0.05,
        obs_noise_velocity: float = 0.1,
        # Camera simulation
        camera_fov: float = 150.0,
        camera_tilt: float = -30.0,
        # Collision settings
        drone_radius: float = 0.15,
        ground_height: float = 0.3,
        ceiling_height: float = 10.0,
        arena_radius: float = 50.0,
        # Reward settings
        gate_reward: float = 50.0,
        crash_penalty: float = -50.0,
        progress_scale: float = 10.0,
        smooth_lambda: float = 0.05,
        velocity_scale: float = 0.5,
        # Random seed
        seed: Optional[int] = None,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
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

        # Reward settings
        self.gate_reward = gate_reward
        self.crash_penalty = crash_penalty
        self.progress_scale = progress_scale
        self.smooth_lambda = smooth_lambda
        self.velocity_scale = velocity_scale

        # Random generator
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self._rng = np.random.default_rng(seed)

        # Create track (shared across all envs)
        gates = self._create_track()
        self.gates = gates

        # Initialize dynamics
        self.dynamics = QuadrotorDynamicsTorch(
            num_envs=num_envs,
            device=device,
            dt=physics_dt,
            control_dt=control_dt,
        )

        # Initialize gate system
        self.gate_system = GateSystemTorch(
            gates=gates,
            num_envs=num_envs,
            device=device,
        )

        # Step counters [batch]
        self.current_step = torch.zeros(num_envs, dtype=torch.long, device=self.device)

        # Previous positions for gate pass detection [batch, 3]
        self.prev_pos = torch.zeros(num_envs, 3, device=self.device, dtype=torch.float32)

        # Previous actions for smoothness reward [batch, 4]
        self.prev_action = torch.zeros(num_envs, 4, device=self.device, dtype=torch.float32)

        # Previous potential for progress reward [batch]
        self.prev_potential = torch.zeros(num_envs, device=self.device, dtype=torch.float32)

        # Episode stats
        self.episode_gates_passed = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.episode_total_reward = torch.zeros(num_envs, device=self.device, dtype=torch.float32)

        # Spaces info (for SB3 compatibility)
        self.single_observation_space_shape = (HYBRID_STATE_DIM,)
        self.single_action_space_shape = (4,)

        # Renderer (for monitor env)
        self._renderer = None
        self._monitor_env_idx = None

    def _create_track(self) -> list[Gate]:
        """Create track based on configuration."""
        if self.track_type == "circle":
            return create_circle_track()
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
                num_gates=self.random_track_gates, rng=self._rng
            )
        elif self.track_type == "straight":
            return create_straight_track()
        elif self.track_type == "drl":
            from .gates import create_drl_track
            return create_drl_track()
        else:
            raise ValueError(f"Unknown track type: {self.track_type}")

    def _get_spawn_states(
        self,
        env_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get initial spawn positions and orientations.

        Args:
            env_ids: [N] env indices to spawn, or None for all

        Returns:
            positions: [N, 3] spawn positions
            orientations: [N, 4] spawn orientations (quaternion)
        """
        if env_ids is None:
            n = self.num_envs
        else:
            n = len(env_ids)

        # Get first gate (all envs start at gate 0)
        gate = self.gates[0]
        gate_pos = torch.tensor(gate.position, device=self.device, dtype=torch.float32)
        gate_forward = torch.tensor(
            gate.rotation @ np.array([0, 0, 1]),
            device=self.device,
            dtype=torch.float32,
        )

        # Spawn behind gate at ground level
        spawn_pos = gate_pos - gate_forward * self.spawn_distance
        spawn_pos[2] = self.ground_height

        # Add per-env noise
        positions = spawn_pos.unsqueeze(0).expand(n, -1).clone()
        positions[:, :2] += torch.randn(n, 2, device=self.device) * self.spawn_noise_pos

        # Orientation: face toward gate with noise
        # Gate yaw=0 faces +Y, drone yaw=0 faces +X, so add pi/2
        target_yaw = gate.yaw + np.pi / 2
        yaws = target_yaw + torch.randn(n, device=self.device) * self.spawn_noise_yaw
        euler = torch.zeros(n, 3, device=self.device, dtype=torch.float32)
        euler[:, 2] = yaws
        orientations = euler_to_quaternion_batch(euler)

        return positions, orientations

    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset specified environments (or all if None).

        Args:
            env_ids: [N] env indices to reset, or None for all

        Returns:
            obs: [batch, 150] observations as numpy
            info: Dict with episode info
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        n = len(env_ids)

        # Get spawn states
        positions, orientations = self._get_spawn_states(env_ids)

        # Reset dynamics
        self.dynamics.reset(
            env_ids=env_ids,
            position=positions,
            orientation=orientations,
        )

        # Reset gate system
        self.gate_system.reset(env_ids)

        # Reset counters
        self.current_step[env_ids] = 0
        self.prev_pos[env_ids] = positions
        self.prev_action[env_ids] = 0.0
        self.prev_potential[env_ids] = 0.0
        self.episode_gates_passed[env_ids] = 0
        self.episode_total_reward[env_ids] = 0.0

        # Build observations
        obs = self._build_observations()

        info = {
            "gates_total": len(self.gates),
        }

        return obs.cpu().numpy(), info

    def _build_observations(self) -> torch.Tensor:
        """Build 150D observations for all envs.

        Returns:
            [batch, 150] observation tensor
        """
        # Get relative pose to current gate [batch, 6]
        pose = self.gate_system.get_relative_pose_batch(
            self.dynamics.position,
            self.dynamics.orientation,
        )

        # Add observation noise
        if self.obs_noise_pose > 0:
            pose = pose + torch.randn_like(pose) * self.obs_noise_pose

        # Simulated covariance [batch, 6]
        covariance = torch.full(
            (self.num_envs, COVARIANCE_DIM),
            0.1,
            device=self.device,
            dtype=torch.float32,
        )

        # Corner confidence (simplified - based on gate visibility)
        # For now, just use distance-based confidence
        gate_dist = self.gate_system.distance_to_current_gate(self.dynamics.position)
        conf = torch.clamp(1.0 - gate_dist / 40.0, 0.3, 1.0)  # [batch]
        corner_conf = conf.unsqueeze(-1).expand(-1, CORNER_CONF_DIM)  # [batch, 4]

        # Velocity: world linear + body angular [batch, 6]
        velocity = torch.cat([
            self.dynamics.velocity,
            self.dynamics.angular_velocity,
        ], dim=-1)

        if self.obs_noise_velocity > 0:
            velocity = velocity + torch.randn_like(velocity) * self.obs_noise_velocity

        # Latent context (small noise) [batch, 128]
        latent = torch.randn(
            self.num_envs, LATENT_DIM,
            device=self.device,
            dtype=torch.float32,
        ) * 0.01

        # Stack all components [batch, 150]
        obs = torch.cat([
            pose,           # [batch, 6]
            covariance,     # [batch, 6]
            corner_conf,    # [batch, 4]
            velocity,       # [batch, 6]
            latent,         # [batch, 128]
        ], dim=-1)

        return obs

    def _compute_potential(self) -> torch.Tensor:
        """Compute potential phi(s) based on progress toward gate.

        Returns:
            [batch] potential values
        """
        # Get relative pose [batch, 6]
        pose = self.gate_system.get_relative_pose_batch(
            self.dynamics.position,
            self.dynamics.orientation,
        )
        # tz (pose[:, 2]) is forward distance, negative = gate in front
        return -pose[:, 2]

    def _get_gate_direction(self) -> torch.Tensor:
        """Get unit vector from drone to current target gate.

        Returns:
            [batch, 3] unit direction vectors
        """
        gate_pos = self.gate_system.get_current_gate_positions()  # [batch, 3]
        drone_pos = self.dynamics.position  # [batch, 3]
        direction = gate_pos - drone_pos
        return direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-8)

    def _check_terminations(self) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Check for episode terminations.

        Returns:
            terminated: [batch] bool tensor
            truncated: [batch] bool tensor
            reasons: List of termination reasons (for info)
        """
        pos = self.dynamics.position
        euler = quaternion_to_euler_batch(self.dynamics.orientation)

        # Time limit -> truncated
        truncated = self.current_step >= self.max_steps

        # Ground collision
        ground_collision = pos[:, 2] < self.ground_height

        # Ceiling collision
        ceiling_collision = pos[:, 2] > self.ceiling_height

        # Arena boundary
        out_of_bounds = torch.norm(pos[:, :2], dim=-1) > self.arena_radius

        # Gate collision
        gate_collision = self.gate_system.check_collision_batch(pos, self.drone_radius)

        # Flipped (extreme orientation)
        flipped = (torch.abs(euler[:, 0]) > np.pi * 0.8) | (torch.abs(euler[:, 1]) > np.pi * 0.8)

        # Combine all termination conditions
        terminated = ground_collision | ceiling_collision | out_of_bounds | gate_collision | flipped

        # Build reason list (for backward compat, but we won't use it much)
        reasons = ["" for _ in range(self.num_envs)]

        return terminated, truncated, reasons

    def _compute_rewards(
        self,
        action: torch.Tensor,
        gate_passed: torch.Tensor,
        terminated: torch.Tensor,
    ) -> torch.Tensor:
        """Compute rewards for all envs.

        Args:
            action: [batch, 4] actions taken
            gate_passed: [batch] bool tensor
            terminated: [batch] bool tensor (crashed)

        Returns:
            [batch] rewards
        """
        rewards = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Gate pass reward
        rewards = rewards + gate_passed.float() * self.gate_reward

        # Crash penalty
        rewards = rewards + terminated.float() * self.crash_penalty

        # Progress reward (potential-based)
        current_potential = self._compute_potential()
        progress = (current_potential - self.prev_potential) * self.progress_scale
        # Avoid fake reward spike on first step or after reset
        valid = self.current_step > 1
        rewards = rewards + torch.where(valid, progress, torch.zeros_like(progress))
        self.prev_potential = current_potential

        # Velocity toward gate reward
        gate_direction = self._get_gate_direction()  # [batch, 3] unit vector to gate
        velocity = self.dynamics.velocity  # [batch, 3]
        velocity_toward = (velocity * gate_direction).sum(dim=-1)  # Dot product
        rewards = rewards + torch.where(valid, velocity_toward * self.velocity_scale, torch.zeros_like(velocity_toward))

        # Smoothness penalty
        action_delta = action - self.prev_action
        smooth_penalty = -self.smooth_lambda * (action_delta ** 2).sum(dim=-1)
        rewards = rewards + torch.where(valid, smooth_penalty, torch.zeros_like(smooth_penalty))

        return rewards

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Take a step in all environments.

        Args:
            actions: [batch, 4] actions as numpy array

        Returns:
            obs: [batch, 150] observations
            rewards: [batch] rewards
            terminateds: [batch] terminated flags
            truncateds: [batch] truncated flags
            infos: Dict with episode info
        """
        # Convert actions to GPU tensor
        action = torch.from_numpy(actions).to(self.device, dtype=torch.float32)
        action = torch.clamp(action, -1, 1)

        # Store previous position for gate detection
        prev_pos = self.dynamics.position.clone()

        # Step physics
        self.dynamics.step(action)
        self.current_step += 1

        # Check gate passes
        gate_passed = self.gate_system.check_pass_batch(
            self.dynamics.position, prev_pos
        )
        self.episode_gates_passed += gate_passed.long()

        # Check terminations
        terminated, truncated, _ = self._check_terminations()

        # Compute rewards
        rewards = self._compute_rewards(action, gate_passed, terminated)
        self.episode_total_reward += rewards

        # Update prev state
        self.prev_pos = self.dynamics.position.clone()
        self.prev_action = action.clone()

        # Build observations
        obs = self._build_observations()

        # Auto-reset done environments
        done = terminated | truncated
        done_ids = done.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            # Store final info before reset
            final_gates = self.episode_gates_passed[done_ids].clone()
            final_rewards = self.episode_total_reward[done_ids].clone()
            final_steps = self.current_step[done_ids].clone()

            # Reset done envs
            self.reset(done_ids)

            # Get fresh observations for reset envs
            obs = self._build_observations()

        # Build info dict
        infos = {
            "gates_passed": self.episode_gates_passed.cpu().numpy().copy(),
            "gates_total": len(self.gates),
        }

        # Add terminal info for SB3 (episode key expected by callbacks)
        # Store BEFORE reset values for proper episode tracking
        if len(done_ids) > 0:
            infos["_terminal_observation"] = obs[done_ids].cpu().numpy()
            infos["_final_episode_lengths"] = final_steps.cpu().numpy()
            infos["_final_episode_rewards"] = final_rewards.cpu().numpy()
            infos["_final_gates_passed"] = final_gates.cpu().numpy()
            infos["_done_ids"] = done_ids.cpu().numpy()

        return (
            obs.cpu().numpy(),
            rewards.cpu().numpy(),
            terminated.cpu().numpy(),
            truncated.cpu().numpy(),
            infos,
        )

    def enable_monitor_env(self, env_idx: int = 0):
        """Enable rendering for a single environment.

        Args:
            env_idx: Which environment to render
        """
        from .renderer import DroneRacingSimRenderer

        self._monitor_env_idx = env_idx
        self._renderer = DroneRacingSimRenderer(
            render_mode="rgb_array",
            camera_fov=self.camera_fov,
            camera_tilt=self.camera_tilt,
        )

    def render_monitor(self) -> Optional[np.ndarray]:
        """Render the monitor environment.

        Returns:
            RGB image array or None if monitor not enabled
        """
        if self._renderer is None or self._monitor_env_idx is None:
            return None

        from .dynamics import QuadrotorState

        # Extract state for monitor env
        idx = self._monitor_env_idx
        state = QuadrotorState(
            position=self.dynamics.position[idx].cpu().numpy(),
            velocity=self.dynamics.velocity[idx].cpu().numpy(),
            orientation=self.dynamics.orientation[idx].cpu().numpy(),
            angular_velocity=self.dynamics.angular_velocity[idx].cpu().numpy(),
        )

        current_gate_idx = int(self.gate_system.current_gate_idx[idx].item())

        return self._renderer.render(
            state=state,
            gates=self.gates,
            current_gate_idx=current_gate_idx,
        )

    def close(self):
        """Clean up resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    @property
    def unwrapped(self):
        """Return self for unwrapped access."""
        return self


class SB3VecEnvWrapper(VecEnv):
    """
    Wrapper to make DroneRacingSimEnvTorch compatible with SB3's VecEnv interface.

    This provides the expected attributes and methods for stable-baselines3.
    Inherits from VecEnv to ensure proper type checking.
    """

    def __init__(self, env: DroneRacingSimEnvTorch):
        self.env = env

        # Create gym-like spaces
        observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(HYBRID_STATE_DIM,),
            dtype=np.float32,
        )
        action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32,
        )

        # Initialize VecEnv base class
        super().__init__(env.num_envs, observation_space, action_space)

        # SB3 VecEnv attributes
        self.metadata = {"render_modes": ["rgb_array"]}

    def reset(self) -> np.ndarray:
        """Reset all environments.

        Returns:
            obs: [num_envs, obs_dim] observations
        """
        obs, _ = self.env.reset()
        return obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Take a step in all environments.

        SB3 expects: obs, rewards, dones, infos
        where dones = terminated OR truncated

        Args:
            actions: [num_envs, action_dim] actions

        Returns:
            obs, rewards, dones, infos
        """
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        dones = terminated | truncated

        # Build mapping from done env indices to their pre-reset episode info
        done_episode_info = {}
        if "_done_ids" in info:
            done_ids = info["_done_ids"]
            for idx, env_id in enumerate(done_ids):
                done_episode_info[int(env_id)] = {
                    "l": int(info["_final_episode_lengths"][idx]),
                    "r": float(info["_final_episode_rewards"][idx]),
                    "gates_passed": int(info["_final_gates_passed"][idx]),
                }

        # SB3 expects list of dicts for infos
        infos = []
        for i in range(self.num_envs):
            env_info = {
                "gates_passed": int(info["gates_passed"][i]),
                "gates_total": info["gates_total"],
            }
            if dones[i] and i in done_episode_info:
                env_info["terminal_observation"] = obs[i]
                env_info["episode"] = done_episode_info[i]
            infos.append(env_info)

        return obs, rewards, dones, infos

    def step_wait(self):
        """For AsyncVecEnv compatibility."""
        pass

    def step_async(self, actions):
        """For AsyncVecEnv compatibility."""
        self._actions = actions

    def close(self):
        """Close the environment."""
        self.env.close()

    def seed(self, seed: Optional[int] = None):
        """Seed the environment."""
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

    def env_method(self, method_name: str, *args, indices=None, **kwargs):
        """Call a method on the underlying environment."""
        if method_name == "render":
            if self.env._renderer is not None:
                return [self.env.render_monitor()]
            return [None] * self.num_envs
        elif method_name == "set_curriculum_stage":
            # Not implemented in torch version yet
            pass
        else:
            method = getattr(self.env, method_name, None)
            if method is not None:
                return method(*args, **kwargs)
        return None

    def get_attr(self, attr_name: str, indices=None):
        """Get an attribute from the environment.

        VecEnv expects a list of values, one per env.
        """
        if attr_name == "render_mode":
            # Return list of render modes (all None for headless training)
            return [None] * self.num_envs
        value = getattr(self.env, attr_name, None)
        # VecEnv expects a list
        if indices is None:
            return [value] * self.num_envs
        return [value] * len(indices)

    def set_attr(self, attr_name: str, value, indices=None):
        """Set an attribute on the environment."""
        setattr(self.env, attr_name, value)

    @property
    def unwrapped(self):
        """Return the unwrapped environment."""
        return self.env

    @property
    def envs(self):
        """Return list containing self for compatibility."""
        return [self]

    def env_is_wrapped(self, wrapper_class, indices=None):
        """Check if environments are wrapped with a given wrapper."""
        return [False] * self.num_envs
