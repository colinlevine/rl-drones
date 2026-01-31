"""State setter for DCL episode reset.

Uses the virtual gamepad to trigger restart in DCL running via Steam/Proton.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .actions import LinuxGamepadHandler
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class DCLResetter:
    """Handles episode reset in DCL using virtual gamepad.

    Reset Mechanism:
        1. Send Start button press via uinput (more reliable than keyboard in Proton)
        2. Wait for cooldown period (2.0s default)
        3. During cooldown, return neutral actions and frozen observations

    The cooldown prevents the agent from learning spawn-related artifacts
    (camera snap, loading screens, etc.).

    Attributes:
        gamepad: Reference to the virtual gamepad handler.
        cooldown_seconds: Time to wait after reset.
        is_cooling_down: Whether currently in cooldown period.
    """

    def __init__(
        self,
        gamepad: LinuxGamepadHandler,
        cooldown_seconds: float = 2.0,
    ):
        """Initialize state setter.

        Args:
            gamepad: Virtual gamepad handler for sending reset button.
            cooldown_seconds: Time to wait after reset before resuming.
        """
        self.gamepad = gamepad
        self.cooldown_seconds = cooldown_seconds

        self._cooldown_start: float = 0.0
        self._is_cooling_down = False
        self._frozen_obs: NDArray[np.float32] | None = None

    def trigger_reset(self, blocking: bool = False) -> None:
        """Trigger a reset in DCL.

        Sends B button press to recover drone and begins cooldown period.

        Args:
            blocking: If True, block until cooldown completes.
                      If False (default), return immediately and use
                      is_cooling_down() to check status.
        """
        logger.info("Episode reset (DCL auto-recovers)")

        # No button press - DCL auto-recovers on crash

        # Begin cooldown
        self._cooldown_start = time.time()
        self._is_cooling_down = True
        self._frozen_obs = None

        logger.debug(f"Reset triggered, cooldown: {self.cooldown_seconds}s")

        if blocking:
            logger.debug("Blocking until cooldown completes...")
            time.sleep(self.cooldown_seconds)
            self._is_cooling_down = False
            logger.debug("Blocking cooldown complete")

    def is_cooling_down(self) -> bool:
        """Check if still in reset cooldown.

        Returns:
            True if cooldown period has not elapsed.
        """
        if not self._is_cooling_down:
            return False

        elapsed = time.time() - self._cooldown_start
        if elapsed >= self.cooldown_seconds:
            self._is_cooling_down = False
            self._frozen_obs = None
            logger.debug("Cooldown complete, resuming normal operation")
            return False

        return True

    def get_cooldown_remaining(self) -> float:
        """Get remaining cooldown time.

        Returns:
            Seconds remaining in cooldown, or 0 if not cooling down.
        """
        if not self._is_cooling_down:
            return 0.0

        elapsed = time.time() - self._cooldown_start
        remaining = max(0.0, self.cooldown_seconds - elapsed)
        return remaining

    def get_cooldown_action(self) -> NDArray[np.float32]:
        """Get neutral action during cooldown.

        Returns:
            Zero action vector (4,).
        """
        return np.zeros(4, dtype=np.float32)

    def set_frozen_obs(self, obs: NDArray[np.float32]) -> None:
        """Set observation to return during cooldown.

        Args:
            obs: Observation vector to freeze.
        """
        self._frozen_obs = obs.copy()

    def get_frozen_obs(self, obs_dim: int = 2080) -> NDArray[np.float32]:
        """Get frozen observation during cooldown.

        Args:
            obs_dim: Expected observation dimension.

        Returns:
            Frozen observation or zeros if none set.
        """
        if self._frozen_obs is not None:
            return self._frozen_obs
        return np.zeros(obs_dim, dtype=np.float32)

    def should_skip_step(self) -> bool:
        """Check if step should be skipped (during cooldown).

        When cooling down:
        - Return frozen observation
        - Apply neutral action
        - Skip reward computation
        - Do not check terminal conditions

        Returns:
            True if step should be skipped.
        """
        return self.is_cooling_down()

    def reset(self) -> None:
        """Reset internal state (without triggering DCL reset).

        Called when episode ends naturally (not via reset trigger).
        """
        self._is_cooling_down = False
        self._frozen_obs = None


class ManualResetter:
    """Fallback resetter that prompts user for manual reset.

    Used when automatic reset via gamepad is not available.
    """

    def __init__(self, cooldown_seconds: float = 3.0):
        """Initialize manual resetter.

        Args:
            cooldown_seconds: Time to wait for user to reset.
        """
        self.cooldown_seconds = cooldown_seconds
        self._cooldown_start: float = 0.0
        self._is_cooling_down = False

    def trigger_reset(self) -> None:
        """Prompt user for manual reset."""
        logger.warning(
            "=== MANUAL RESET REQUIRED ===\n"
            "Press Escape in DCL to restart the race.\n"
            f"Waiting {self.cooldown_seconds} seconds..."
        )
        self._cooldown_start = time.time()
        self._is_cooling_down = True

    def is_cooling_down(self) -> bool:
        """Check if still in cooldown."""
        if not self._is_cooling_down:
            return False

        elapsed = time.time() - self._cooldown_start
        if elapsed >= self.cooldown_seconds:
            self._is_cooling_down = False
            return False

        return True

    def get_cooldown_action(self) -> NDArray[np.float32]:
        """Get neutral action during cooldown."""
        return np.zeros(4, dtype=np.float32)

    def should_skip_step(self) -> bool:
        """Check if step should be skipped."""
        return self.is_cooling_down()

    def reset(self) -> None:
        """Reset internal state."""
        self._is_cooling_down = False
