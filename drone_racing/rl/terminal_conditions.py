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
        self._pose_history: deque[NDArray[np.float32]] = deque(maxlen=crash_window)
        self._obs_history: deque[NDArray[np.float32]] = deque(maxlen=static_window)
        self._had_high_variance = False

    def reset(self) -> None:
        """Reset state for new episode."""
        current_time = time.time()
        self._last_gate_time = current_time
        self._episode_start_time = current_time
        self._pose_history.clear()
        self._obs_history.clear()
        self._had_high_variance = False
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

    def _check_crash(self, obs: NDArray[np.float32]) -> bool:
        """Check for crash based on pose patterns.

        Crash detection:
        1. High pose variance (shaking during crash)
        2. Followed by static observations (respawn/stuck)

        Args:
            obs: Current stacked observation.

        Returns:
            True if crash detected.
        """
        single_obs = self._extract_latest_frame(obs)
        pose = self._get_delta_pose(single_obs)

        # Update histories
        self._pose_history.append(pose.copy())
        self._obs_history.append(single_obs.copy())

        # Need enough history for detection
        if len(self._pose_history) < self.crash_window:
            return False

        # Step 1: Check for high pose variance (crash shaking)
        pose_array = np.array(self._pose_history)
        pose_variance = np.var(pose_array, axis=0).sum()

        if pose_variance > self.pose_variance_threshold:
            self._had_high_variance = True
            logger.debug(f"High pose variance detected: {pose_variance:.4f}")

        # Step 2: Check for static observations after high variance
        if self._had_high_variance and len(self._obs_history) >= self.static_window:
            obs_array = np.array(list(self._obs_history)[-self.static_window:])
            # Calculate max change between consecutive frames
            obs_diffs = np.abs(np.diff(obs_array, axis=0))
            max_change = obs_diffs.max()

            if max_change < self.static_threshold:
                logger.info(
                    f"Crash detected: high variance + static "
                    f"(max_change={max_change:.6f})"
                )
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

        # Check timeout (truncation, not termination)
        if self._check_timeout():
            info["timeout"] = True
            return False, True, info

        # Check crash (true termination)
        if self._check_crash(obs):
            info["crash"] = True
            return True, False, info

        return False, False, info

    def is_crashed(self) -> bool:
        """Check if the most recent check detected a crash.

        Returns:
            True if crash was detected.
        """
        # Check if we have static observations after high variance
        if not self._had_high_variance:
            return False

        if len(self._obs_history) < self.static_window:
            return False

        obs_array = np.array(list(self._obs_history)[-self.static_window:])
        obs_diffs = np.abs(np.diff(obs_array, axis=0))
        max_change = obs_diffs.max()

        return max_change < self.static_threshold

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
