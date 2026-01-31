"""Terminal conditions for drone racing episodes.

Detects episode termination due to timeout or crash.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Observation indices (within single 520D frame)
POSE_START = 512
POSE_END = 518

# Single frame observation size
SINGLE_OBS_DIM = 520


class EndCondition:
    """Episode termination detector.

    Terminates episodes on:
        1. Timeout: No gate passed in specified time window.
        2. Crash detection:
            - High variance in 6-DoF pose over short window (shaking)
            - Followed by static/unchanging observations (stuck)

    Attributes:
        timeout_seconds: Max seconds since last gate pass before timeout.
        pose_variance_threshold: Variance threshold for crash shake detection.
        static_threshold: Max observation change to consider static.
        crash_window: Number of frames to analyze for crash detection.
    """

    def __init__(
        self,
        timeout_seconds: float = 20.0,
        pose_variance_threshold: float = 0.5,
        static_threshold: float = 0.01,
        crash_window: int = 10,
        static_window: int = 5,
    ):
        """Initialize terminal condition detector.

        Args:
            timeout_seconds: Time since last gate before timeout termination.
            pose_variance_threshold: Pose variance indicating crash shake.
            static_threshold: Observation change below this = static.
            crash_window: Frames to check for pose variance.
            static_window: Frames to check for static detection.
        """
        self.timeout_seconds = timeout_seconds
        self.pose_variance_threshold = pose_variance_threshold
        self.static_threshold = static_threshold
        self.crash_window = crash_window
        self.static_window = static_window

        # State tracking
        self._last_gate_time: float = 0.0
        self._episode_start_time: float = 0.0
        self._pose_history: deque[NDArray[np.float32]] = deque(maxlen=2)  # Only need last 2 for delta
        self._respawned = False

    def reset(self) -> None:
        """Reset state for new episode."""
        current_time = time.time()
        self._last_gate_time = current_time
        self._episode_start_time = current_time
        self._pose_history.clear()
        self._respawned = False
        logger.debug("EndCondition reset")

    def on_gate_passed(self) -> None:
        """Call when a gate is passed to reset timeout."""
        self._last_gate_time = time.time()
        logger.debug("Gate pass registered, timeout reset")

    def _extract_latest_frame(self, obs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Extract the most recent frame from stacked observation.

        Args:
            obs: Stacked observation (2080D = 4 x 520D).

        Returns:
            Latest single-frame observation (520D).
        """
        return obs[-SINGLE_OBS_DIM:]

    def _get_delta_pose(self, single_obs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Extract delta pose from single observation.

        Args:
            single_obs: Single-frame observation (520D).

        Returns:
            Delta pose (tx, ty, tz, rx, ry, rz).
        """
        return single_obs[POSE_START:POSE_END]

    def _check_timeout(self) -> bool:
        """Check if episode timed out.

        Returns:
            True if time since last gate exceeds threshold.
        """
        elapsed = time.time() - self._last_gate_time
        timed_out = elapsed > self.timeout_seconds
        if timed_out:
            logger.info(f"Episode timeout: {elapsed:.1f}s since last gate")
        return timed_out

    def _check_respawn(self, obs: NDArray[np.float32]) -> bool:
        """Check for respawn by detecting position teleport.

        When drone crashes, DCL auto-recovers by teleporting back to start.
        We detect this as a sudden large jump in position.

        Args:
            obs: Current stacked observation.

        Returns:
            True if respawn detected.
        """
        single_obs = self._extract_latest_frame(obs)
        pose = self._get_delta_pose(single_obs)

        # Store previous pose for comparison
        prev_pose = self._pose_history[-1] if self._pose_history else None
        self._pose_history.append(pose.copy())

        if prev_pose is None:
            return False

        # Check for large position jump (teleport) - just translation (first 3 elements)
        position_delta = np.linalg.norm(pose[:3] - prev_pose[:3])

        if position_delta > self.pose_variance_threshold:
            logger.info(f"Respawn detected: position jump {position_delta:.2f}")
            self._respawned = True
            return True

        return False

    def check(
        self, obs: NDArray[np.float32], gate_passed: bool = False
    ) -> tuple[bool, bool, dict[str, bool]]:
        """Check if episode should terminate.

        Args:
            obs: Current stacked observation.
            gate_passed: Whether a gate was passed this step.

        Returns:
            Tuple of (terminated, truncated, info):
                - terminated: True if episode ended naturally (crash)
                - truncated: True if episode was cut short (timeout)
                - info: Dict with termination reason flags
        """
        # Update gate time if passed
        if gate_passed:
            self.on_gate_passed()

        info = {
            "timeout": False,
            "crash": False,
        }

        # No termination here - only dark screen detection in env ends episodes
        return False, False, info

    def is_crashed(self) -> bool:
        """Check if the most recent check detected a respawn.

        Returns:
            True if respawn was detected (indicates crash happened).
        """
        return self._respawned

    def get_episode_time(self) -> float:
        """Get time elapsed in current episode.

        Returns:
            Seconds since episode start.
        """
        return time.time() - self._episode_start_time

    def get_time_since_gate(self) -> float:
        """Get time since last gate pass.

        Returns:
            Seconds since last gate.
        """
        return time.time() - self._last_gate_time
