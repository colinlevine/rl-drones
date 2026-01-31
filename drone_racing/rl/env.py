"""Gymnasium environment for DCL drone racing.

Composes observation builder, action handler, reward function, terminal
conditions, and state setter into a complete RL environment.

Usage:
    1. Launch DCL via Steam first
    2. Create environment: env = DroneRacingEnv()
    3. Train with SB3: model.learn(total_timesteps=1_000_000)

Note:
    This environment does NOT launch DCL automatically. The game must be
    running before creating the environment.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .actions import LinuxGamepadHandler
from .obs_builders import PerceptionObsBuilder, TOTAL_OBS_DIM
from .obs_builders_v2 import PerceptionObsBuilderV2, TOTAL_OBS_DIM_V2
from .rewards import RacingReward
from .rewards_v2 import RacingRewardV2
from .state_setters import DCLResetter
from .terminal_conditions import EndCondition

logger = logging.getLogger(__name__)


class DroneRacingEnv(gym.Env):
    """Gymnasium environment for DCL drone racing RL.

    Observation Space:
        Box(shape=(2080,), dtype=float32)
        4 stacked frames × 520D per frame:
            - 512D visual features
            - 6D delta pose
            - 2D gate centroid

    Action Space:
        Box(low=-1, high=1, shape=(4,), dtype=float32)
        Continuous control:
            [0] Throttle: +1=up (max thrust), -1=down (no thrust)
            [1] Yaw: -1=left, 1=right
            [2] Pitch: -1=forward, 1=backward
            [3] Roll: -1=left, 1=right

    Lifecycle:
        - DCL must be running via Steam before env creation
        - On reset(), finds DCL window and focuses it
        - On step(), captures screen, runs inference, sends actions
        - On close(), releases virtual gamepad

    Example:
        >>> env = DroneRacingEnv()
        >>> obs, info = env.reset()
        >>> for _ in range(1000):
        ...     action = env.action_space.sample()
        ...     obs, reward, term, trunc, info = env.step(action)
        ...     if term or trunc:
        ...         obs, info = env.reset()
        >>> env.close()
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/best_model.pt",
        device: str = "cuda",
        use_compile: bool = True,
        render_mode: str | None = None,
        # Reward parameters
        gate_reward: float = 10.0,
        crash_penalty: float = -100.0,
        directional_scale: float = 1.0,
        velocity_scale: float = 0.5,
        # Terminal parameters
        timeout_seconds: float = 20.0,
        # Reset parameters
        reset_cooldown: float = 0.0,
        # V2 architecture mode
        use_v2: bool = False,
        # V2 Reward parameters (SOTA reward function)
        hinge_threshold: float = 0.8,
        hinge_lambda: float = 2.0,
        hinge_k: float = 5.0,
        progress_scale: float = 1.0,
        smooth_lambda: float = 0.1,
        v2_gate_reward: float = 20.0,
        v2_crash_penalty: float = -100.0,
    ):
        """Initialize drone racing environment.

        Args:
            checkpoint_path: Path to Phase 1 model checkpoint.
            device: Torch device ('cuda' or 'cpu').
            use_compile: Whether to use torch.compile optimization.
            render_mode: Rendering mode (only 'human' supported).
            gate_reward: Reward for passing a gate.
            crash_penalty: Penalty for crashing.
            directional_scale: Scale for directional reward.
            velocity_scale: Scale for velocity reward.
            timeout_seconds: Time before timeout termination.
            reset_cooldown: Cooldown time after reset.
        """
        super().__init__()

        self.render_mode = render_mode
        self._use_v2 = use_v2

        # Define observation space based on architecture version
        obs_dim = TOTAL_OBS_DIM_V2 if use_v2 else TOTAL_OBS_DIM
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32,
        )

        # Store parameters for lazy initialization
        self._checkpoint_path = checkpoint_path
        self._device = device
        self._use_compile = use_compile
        self._reward_params = {
            "gate_reward": gate_reward,
            "crash_penalty": crash_penalty,
            "directional_scale": directional_scale,
            "velocity_scale": velocity_scale,
        }
        self._reward_params_v2 = {
            "hinge_threshold": hinge_threshold,
            "hinge_lambda": hinge_lambda,
            "hinge_k": hinge_k,
            "progress_scale": progress_scale,
            "smooth_lambda": smooth_lambda,
            "gate_reward": v2_gate_reward,
            "crash_penalty": v2_crash_penalty,
        }
        self._timeout_seconds = timeout_seconds
        self._reset_cooldown = reset_cooldown

        # Components (lazy initialized)
        self._obs_builder: PerceptionObsBuilder | PerceptionObsBuilderV2 | None = None
        self._gamepad: LinuxGamepadHandler | None = None
        self._reward: RacingReward | RacingRewardV2 | None = None
        self._terminal: EndCondition | None = None
        self._resetter: DCLResetter | None = None

        # State
        self._initialized = False
        self._current_obs: np.ndarray | None = None
        self._step_count = 0
        self._episode_count = 0
        self._total_reward = 0.0
        self._gates_passed_episode = 0

        logger.info("DroneRacingEnv created (components not yet initialized)")

    def _initialize_components(self) -> None:
        """Initialize all components (lazy initialization).

        Called on first reset() to allow DCL to be started after env creation.
        """
        if self._initialized:
            return

        logger.info("Initializing environment components...")

        # Initialize observation builder based on architecture version
        if self._use_v2:
            logger.info("Using V2 architecture (150D hybrid state)")
            self._obs_builder = PerceptionObsBuilderV2(
                checkpoint_path=self._checkpoint_path,
                device=self._device,
                use_compile=self._use_compile,
            )
        else:
            logger.info("Using V1 architecture (2080D stacked features)")
            self._obs_builder = PerceptionObsBuilder(
                checkpoint_path=self._checkpoint_path,
                device=self._device,
                use_compile=self._use_compile,
            )

        # Initialize virtual gamepad
        try:
            self._gamepad = LinuxGamepadHandler()
        except RuntimeError as e:
            logger.error(f"Failed to create virtual gamepad: {e}")
            logger.error("Training will not work without gamepad access.")
            raise

        # Initialize reward function based on architecture version
        if self._use_v2:
            self._reward = RacingRewardV2(**self._reward_params_v2)
            logger.info("Using V2 SOTA reward function")
        else:
            self._reward = RacingReward(**self._reward_params)

        # Initialize terminal condition
        self._terminal = EndCondition(timeout_seconds=self._timeout_seconds)

        # Initialize state setter
        self._resetter = DCLResetter(
            gamepad=self._gamepad,
            cooldown_seconds=self._reset_cooldown,
        )

        self._initialized = True
        logger.info("All components initialized successfully")

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment for new episode.

        Args:
            seed: Random seed (unused, DCL is deterministic).
            options: Additional options (unused).

        Returns:
            Tuple of (initial_observation, info_dict).
        """
        super().reset(seed=seed)

        # Lazy initialization
        self._initialize_components()

        # Find and focus DCL window
        if not self._obs_builder.update_capture_region():
            logger.warning(
                "DCL window not found. Ensure DCL is running via Steam."
            )

        self._obs_builder.focus_dcl_window()

        # Send min throttle before episode starts to prevent drift
        self._gamepad.send_action(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        # Trigger reset in DCL
        if self._episode_count > 0:
            self._resetter.trigger_reset()

            # Wait for cooldown
            while self._resetter.is_cooling_down():
                # Keep sending min throttle during cooldown
                self._gamepad.send_action(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                time.sleep(0.05)

        # Reset all components
        self._obs_builder.reset()
        self._reward.reset()
        self._terminal.reset()
        self._resetter.reset()

        # Get initial observation
        self._current_obs = self._obs_builder.get_observation()

        # Reset counters
        self._step_count = 0
        self._episode_count += 1
        self._total_reward = 0.0
        self._gates_passed_episode = 0

        info = {
            "episode": self._episode_count,
        }

        logger.info(f"Episode {self._episode_count} started")
        return self._current_obs.copy(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one environment step.

        Args:
            action: 4D continuous action in [-1, 1].

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        if not self._initialized:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        # Check if in cooldown
        if self._resetter.should_skip_step():
            # During cooldown, return frozen state
            obs_dim = TOTAL_OBS_DIM_V2 if self._use_v2 else TOTAL_OBS_DIM
            self._gamepad.send_neutral()
            return (
                self._resetter.get_frozen_obs(obs_dim),
                0.0,
                False,
                False,
                {"cooldown": True},
            )

        # Clip action
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Check for dark screen (loading/respawn) and episode reset
        reset_detected = False
        is_dark = False
        if self._use_v2:
            reset_detected, is_dark = self._obs_builder.check_episode_reset(threshold=30.0)
            if is_dark:
                # Override action with min throttle to prevent drift during loading
                action = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        # Send action to gamepad
        self._gamepad.send_action(action)

        # Small delay to let action take effect before capture
        # This helps synchronize action -> visual feedback
        time.sleep(0.005)

        # Get new observation
        self._current_obs = self._obs_builder.get_observation()

        # Check terminal conditions
        # Extract gate position info based on architecture version
        if self._use_v2:
            # V2: pose[0:6] contains (tx, ty, tz, rx, ry, rz)
            # Gate position is in first 3 elements of pose
            gate_pose = self._current_obs[0:6]
        else:
            # V1: gate_centroid is at indices [518, 519] of last frame
            single_obs = self._current_obs[-520:]
            gate_centroid = single_obs[[518, 519]]

        # Check for crash/respawn via dark-to-light transition
        is_crashed = False
        if self._use_v2 and reset_detected:
            is_crashed = True
            logger.info("Episode reset detected: dark-to-light transition")

        # Check terminal conditions (timeout)
        terminated, truncated, term_info = self._terminal.check(
            self._current_obs,
            gate_passed=False,
        )

        # Override with reset detection for V2
        if self._use_v2 and reset_detected:
            terminated = True
            term_info["crash"] = True

        # Compute reward
        if self._use_v2:
            # V2: Pass cached corners to SOTA reward function
            corners = self._obs_builder.last_corners
            reward, reward_info = self._reward.compute(
                self._current_obs,
                action,
                corners=corners,
                is_crashed=is_crashed,
            )
        else:
            reward, reward_info = self._reward.compute(
                self._current_obs,
                action,
                is_crashed=is_crashed,
            )

        # Update gate pass in terminal condition if detected
        gate_passed = reward_info.get("gate", 0) > 0
        if gate_passed:
            self._gates_passed_episode += 1
            self._terminal.on_gate_passed()
            # Re-check terminal conditions with gate pass
            terminated, truncated, term_info = self._terminal.check(
                self._current_obs,
                gate_passed=True,
            )

        # Update counters
        self._step_count += 1
        self._total_reward += reward

        # Build info dict
        info = {
            "step": self._step_count,
            "episode_reward": self._total_reward,
            "episode_time": self._terminal.get_episode_time(),
            "gate_passed": gate_passed,
            "gates_passed": self._gates_passed_episode,
            **reward_info,
            **term_info,
        }

        if terminated or truncated:
            info["episode_length"] = self._step_count
            info["final_reward"] = self._total_reward
            logger.info(
                f"Episode {self._episode_count} ended: "
                f"steps={self._step_count}, reward={self._total_reward:.2f}, "
                f"reason={'crash' if term_info.get('crash') else 'timeout' if term_info.get('timeout') else 'unknown'}"
            )

            # Set frozen observation for potential post-episode queries
            self._resetter.set_frozen_obs(self._current_obs)

        return self._current_obs.copy(), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Render the environment.

        For 'human' mode, DCL provides its own rendering.

        Returns:
            None (DCL handles its own display).
        """
        if self.render_mode == "human":
            # DCL renders itself, nothing to do
            pass
        return None

    def close(self) -> None:
        """Clean up resources."""
        logger.info("Closing DroneRacingEnv...")

        if self._gamepad is not None:
            self._gamepad.close()
            self._gamepad = None

        if self._obs_builder is not None:
            self._obs_builder.close()
            self._obs_builder = None

        self._initialized = False
        logger.info("Environment closed")

    def get_obs_builder(self) -> PerceptionObsBuilder | None:
        """Get observation builder for diagnostics."""
        return self._obs_builder

    def get_gamepad(self) -> LinuxGamepadHandler | None:
        """Get gamepad handler for diagnostics."""
        return self._gamepad

    def set_curriculum_stage(self, stage: int) -> None:
        """Update curriculum parameters based on training stage.

        Only applies to V2 mode with RacingRewardV2.

        Stage 1 (Discovery): v_max=10m/s, hinge=0.75 - learn to look at gates
        Stage 2 (Refinement): v_max=15m/s, hinge=0.85 - moderate banking
        Stage 3 (High Speed): v_max=20m/s, hinge=0.90 - near race pace
        Stage 4 (Superhuman): v_max=None, hinge=0.95 - full send

        Args:
            stage: Curriculum stage (1-4)
        """
        if not self._use_v2:
            logger.warning("Curriculum only supported in V2 mode")
            return

        if self._reward is None:
            logger.warning("Reward function not initialized")
            return

        self._reward.curriculum_stage = stage

        if stage == 1:
            self._reward.set_curriculum_params(
                velocity_max=10.0,
                hinge_threshold=0.75,
            )
        elif stage == 2:
            self._reward.set_curriculum_params(
                velocity_max=15.0,
                hinge_threshold=0.85,
            )
        elif stage == 3:
            self._reward.set_curriculum_params(
                velocity_max=20.0,
                hinge_threshold=0.90,
            )
        else:  # stage 4
            self._reward.set_curriculum_params(
                velocity_max=None,  # No cap - full send
                hinge_threshold=0.95,
            )

        logger.info(f"Curriculum stage set to {stage}")

    def update_curriculum(self, success_rate: float) -> None:
        """Adaptively update curriculum based on success rate.

        If success_rate > 0.8: advance to next stage.

        Args:
            success_rate: Recent success rate (0.0 to 1.0)
        """
        if not self._use_v2:
            return

        if self._reward is None:
            return

        if success_rate > 0.8:
            current = self._reward.curriculum_stage
            if current < 4:
                self.set_curriculum_stage(current + 1)
                logger.info(
                    f"Curriculum advanced: stage {current} -> {current + 1} "
                    f"(success_rate={success_rate:.2f})"
                )

    def get_curriculum_stage(self) -> int:
        """Get current curriculum stage.

        Returns:
            Current stage (1-4), or 0 if not in V2 mode.
        """
        if not self._use_v2 or self._reward is None:
            return 0
        return self._reward.curriculum_stage


def make_env(
    checkpoint_path: str = "checkpoints/best_model.pt",
    device: str = "cuda",
    use_v2: bool = False,
    **kwargs,
) -> DroneRacingEnv:
    """Factory function to create DroneRacingEnv.

    Convenience function for SB3 integration.

    Args:
        checkpoint_path: Path to model checkpoint.
            V1: "checkpoints/best_model.pt"
            V2: "checkpoints/best_model_v2.pt"
        device: Torch device.
        use_v2: Use V2 architecture (150D hybrid state) instead of V1 (2080D).
        **kwargs: Additional arguments passed to DroneRacingEnv.

    Returns:
        Configured DroneRacingEnv instance.
    """
    return DroneRacingEnv(
        checkpoint_path=checkpoint_path,
        device=device,
        use_v2=use_v2,
        **kwargs,
    )


def make_env_v2(
    checkpoint_path: str = "checkpoints/best_model_v2.pt",
    device: str = "cuda",
    **kwargs,
) -> DroneRacingEnv:
    """Factory function to create V2 DroneRacingEnv.

    Convenience function for V2 architecture with mHC policy.

    Args:
        checkpoint_path: Path to V2 model checkpoint.
        device: Torch device.
        **kwargs: Additional arguments passed to DroneRacingEnv.

    Returns:
        Configured DroneRacingEnv with V2 architecture.
    """
    return make_env(
        checkpoint_path=checkpoint_path,
        device=device,
        use_v2=True,
        **kwargs,
    )
