"""Reward function for drone racing RL.

Combines multiple reward signals to encourage gate passing, directional
flight, and penalize crashes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Observation indices (within single 520D frame)
FEATURE_START = 0
FEATURE_END = 512
POSE_START = 512
POSE_END = 518
GATE_CX_IDX = 518
GATE_CY_IDX = 519

# Single frame observation size
SINGLE_OBS_DIM = 520


class RacingReward:
    """Multi-component reward function for drone racing.

    Reward Components:
        1. Gate Reward (+10.0): Triggered when gate centroid moves from
           visible (near center) to not visible (passed through).

        2. Directional Reward (continuous): Negative distance from gate
           centroid to screen center. Encourages keeping gate centered.

        3. Velocity Reward (bonus): Positive reward for forward motion
           based on predicted tz (forward translation).

        4. Crash Penalty (-100.0): Large negative reward on crash detection
           (handled by terminal condition, applied here for consistency).

    Attributes:
        gate_reward: Reward for passing through a gate.
        crash_penalty: Penalty for crashing.
        directional_scale: Scaling factor for directional reward.
        velocity_scale: Scaling factor for velocity reward.
    """

    def __init__(
        self,
        gate_reward: float = 10.0,
        crash_penalty: float = -100.0,
        directional_scale: float = 1.0,
        velocity_scale: float = 0.5,
        gate_center_threshold: float = 0.3,
        gate_exit_threshold: float = 0.1,
    ):
        """Initialize reward function.

        Args:
            gate_reward: Reward for passing through a gate.
            crash_penalty: Penalty for crashing.
            directional_scale: Scaling for continuous directional reward.
            velocity_scale: Scaling for velocity bonus.
            gate_center_threshold: Max distance from center to consider gate "centered".
            gate_exit_threshold: Threshold for detecting gate exit (centroid near edge).
        """
        self.gate_reward = gate_reward
        self.crash_penalty = crash_penalty
        self.directional_scale = directional_scale
        self.velocity_scale = velocity_scale
        self.gate_center_threshold = gate_center_threshold
        self.gate_exit_threshold = gate_exit_threshold

        # State tracking for gate detection
        self._prev_gate_centroid: NDArray[np.float32] | None = None
        self._gate_was_centered = False

    def reset(self) -> None:
        """Reset internal state (call on episode reset)."""
        self._prev_gate_centroid = None
        self._gate_was_centered = False

    def _extract_latest_frame(self, obs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Extract the most recent frame from stacked observation.

        Args:
            obs: Stacked observation (2080D = 4 x 520D).

        Returns:
            Latest single-frame observation (520D).
        """
        # Last frame is at the end of the stacked observation
        return obs[-SINGLE_OBS_DIM:]

    def _get_gate_centroid(self, single_obs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Extract gate centroid from single observation.

        Args:
            single_obs: Single-frame observation (520D).

        Returns:
            Gate centroid (cx, cy) in [0, 1].
        """
        return single_obs[[GATE_CX_IDX, GATE_CY_IDX]]

    def _get_delta_pose(self, single_obs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Extract delta pose from single observation.

        Args:
            single_obs: Single-frame observation (520D).

        Returns:
            Delta pose (tx, ty, tz, rx, ry, rz).
        """
        return single_obs[POSE_START:POSE_END]

    def _distance_from_center(self, centroid: NDArray[np.float32]) -> float:
        """Calculate Euclidean distance from screen center.

        Args:
            centroid: Gate centroid (cx, cy) in [0, 1].

        Returns:
            Distance from (0.5, 0.5).
        """
        center = np.array([0.5, 0.5], dtype=np.float32)
        return float(np.linalg.norm(centroid - center))

    def _detect_gate_pass(self, centroid: NDArray[np.float32]) -> bool:
        """Detect if drone has passed through a gate.

        Gate pass is detected when:
        1. Gate was previously centered (visible and near screen center)
        2. Gate centroid suddenly moves to edge or outside view

        Args:
            centroid: Current gate centroid.

        Returns:
            True if gate pass detected.
        """
        if self._prev_gate_centroid is None:
            return False

        # Check if gate was centered in previous frame
        prev_dist = self._distance_from_center(self._prev_gate_centroid)
        was_centered = prev_dist < self.gate_center_threshold

        # Check if gate has moved significantly (passed through or left view)
        curr_dist = self._distance_from_center(centroid)

        # Gate pass: was centered, now at edge or beyond
        # We detect this by looking for centroid moving from center toward edges
        is_at_edge = (
            centroid[0] < self.gate_exit_threshold
            or centroid[0] > (1 - self.gate_exit_threshold)
            or centroid[1] < self.gate_exit_threshold
            or centroid[1] > (1 - self.gate_exit_threshold)
        )

        # Also detect sudden jump in centroid position (gate passed, new gate visible)
        centroid_jump = np.linalg.norm(centroid - self._prev_gate_centroid) > 0.4

        gate_passed = was_centered and (is_at_edge or centroid_jump)

        if gate_passed:
            logger.debug(
                f"Gate pass detected: prev_dist={prev_dist:.3f}, "
                f"curr_dist={curr_dist:.3f}, edge={is_at_edge}, jump={centroid_jump}"
            )

        return gate_passed

    def compute(
        self,
        obs: NDArray[np.float32],
        action: NDArray[np.float32],
        is_crashed: bool = False,
    ) -> tuple[float, dict[str, float]]:
        """Compute reward for a transition.

        Args:
            obs: Current stacked observation (2080D).
            action: Action taken (4D).
            is_crashed: Whether crash was detected.

        Returns:
            Tuple of (total_reward, info_dict with component breakdown).
        """
        single_obs = self._extract_latest_frame(obs)
        centroid = self._get_gate_centroid(single_obs)
        delta_pose = self._get_delta_pose(single_obs)

        reward_components = {}
        total_reward = 0.0

        # 1. Crash penalty
        if is_crashed:
            reward_components["crash"] = self.crash_penalty
            total_reward += self.crash_penalty
        else:
            reward_components["crash"] = 0.0

        # 2. Gate pass reward
        if self._detect_gate_pass(centroid):
            reward_components["gate"] = self.gate_reward
            total_reward += self.gate_reward
        else:
            reward_components["gate"] = 0.0

        # 3. Directional reward (keep gate centered)
        dist = self._distance_from_center(centroid)
        directional = -dist * self.directional_scale
        reward_components["directional"] = directional
        total_reward += directional

        # 4. Velocity reward (encourage forward motion)
        # tz is forward translation in pose prediction
        forward_vel = delta_pose[2]  # tz component
        velocity_reward = max(0, forward_vel) * self.velocity_scale
        reward_components["velocity"] = velocity_reward
        total_reward += velocity_reward

        # Update state for next step
        self._prev_gate_centroid = centroid.copy()

        reward_components["total"] = total_reward
        return total_reward, reward_components

    def get_reward_weights(self) -> dict[str, float]:
        """Get current reward weights for logging/tuning.

        Returns:
            Dict of reward component weights.
        """
        return {
            "gate_reward": self.gate_reward,
            "crash_penalty": self.crash_penalty,
            "directional_scale": self.directional_scale,
            "velocity_scale": self.velocity_scale,
        }
