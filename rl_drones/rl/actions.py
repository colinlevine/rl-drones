"""Linux virtual gamepad handler for DCL control.

Uses python-uinput to create a virtual Xbox 360 controller recognized
by DCL running via Steam/Proton.

Setup Requirements:
    # Add user to uinput group
    sudo groupadd -f uinput
    sudo usermod -aG uinput $USER
    echo 'KERNEL=="uinput", GROUP="uinput", MODE="0660"' | sudo tee /etc/udev/rules.d/99-uinput.rules
    sudo udevadm control --reload-rules
    # Log out and back in for group changes to take effect
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Module-level reference for kill switch cleanup
_active_gamepad: "LinuxGamepadHandler | None" = None

# Axis range for Xbox 360 controller
AXIS_MIN = -32768
AXIS_MAX = 32767


def _kill_switch_handler() -> None:
    """Emergency stop handler triggered by Ctrl+Shift+K."""
    logger.warning("KILL SWITCH ACTIVATED - Emergency stop!")
    global _active_gamepad
    if _active_gamepad is not None:
        try:
            _active_gamepad._emergency_release()
        except Exception as e:
            logger.error(f"Error during emergency release: {e}")
    sys.exit(0)


def _atexit_cleanup() -> None:
    """Cleanup handler registered with atexit as backup safety."""
    global _active_gamepad
    if _active_gamepad is not None:
        try:
            _active_gamepad._emergency_release()
            logger.info("Gamepad released via atexit handler")
        except Exception:
            pass  # Best effort cleanup


def _start_kill_switch_listener() -> None:
    """Start global keyboard listener for kill switch (Ctrl+Shift+K)."""
    try:
        from pynput import keyboard

        def on_activate():
            _kill_switch_handler()

        hotkey = keyboard.GlobalHotKeys({"<ctrl>+<shift>+k": on_activate})
        hotkey.daemon = True
        hotkey.start()
        logger.info("Kill switch listener started (Ctrl+Shift+K to emergency stop)")
    except ImportError:
        logger.warning(
            "pynput not installed - kill switch disabled. "
            "Install with: pip install pynput"
        )
    except Exception as e:
        logger.warning(f"Failed to start kill switch listener: {e}")


def _check_uinput_access() -> bool:
    """Check if /dev/uinput is accessible."""
    if not os.path.exists("/dev/uinput"):
        logger.error("/dev/uinput does not exist. Is the uinput module loaded?")
        return False
    if not os.access("/dev/uinput", os.W_OK):
        logger.error(
            "/dev/uinput is not writable. Add user to 'uinput' group:\n"
            "  sudo groupadd -f uinput\n"
            "  sudo usermod -aG uinput $USER\n"
            "  echo 'KERNEL==\"uinput\", GROUP=\"uinput\", MODE=\"0660\"' | "
            "sudo tee /etc/udev/rules.d/99-uinput.rules\n"
            "  sudo udevadm control --reload-rules\n"
            "Then log out and back in."
        )
        return False
    return True


class LinuxGamepadHandler:
    """Virtual Xbox 360 controller for sending actions to DCL.

    Creates a virtual gamepad using python-uinput that DCL (via Proton)
    recognizes as a standard Xbox 360 controller.

    Action mapping (4D continuous action vector in [-1, 1]):
        action[0] -> ABS_Y (Throttle: +1=full up, -1=full down)
                     NOTE: Inverted internally for Xbox Y-axis convention
        action[1] -> ABS_X (Yaw: -1=left, 1=right)
        action[2] -> ABS_RY (Pitch: -1=forward, 1=backward)
        action[3] -> ABS_RX (Roll: -1=left, 1=right)

    Attributes:
        device: The uinput virtual device.
        _last_action: Last action sent for debugging.
    """

    def __init__(self, device_name: str = "rl-drones Virtual Xbox 360"):
        """Initialize virtual gamepad.

        Args:
            device_name: Name for the virtual device.

        Raises:
            RuntimeError: If /dev/uinput is not accessible.
            ImportError: If python-uinput is not installed.
        """
        if not _check_uinput_access():
            raise RuntimeError(
                "Cannot access /dev/uinput. See module docstring for setup."
            )

        try:
            import uinput
        except ImportError as e:
            raise ImportError(
                "python-uinput not installed. Run: pip install python-uinput"
            ) from e

        # Define Xbox 360-like controller capabilities
        # Using standard Xbox 360 axis codes
        self._events = (
            # Left stick
            uinput.ABS_X + (AXIS_MIN, AXIS_MAX, 0, 0),
            uinput.ABS_Y + (AXIS_MIN, AXIS_MAX, 0, 0),
            # Right stick
            uinput.ABS_RX + (AXIS_MIN, AXIS_MAX, 0, 0),
            uinput.ABS_RY + (AXIS_MIN, AXIS_MAX, 0, 0),
            # Triggers (for potential future use)
            uinput.ABS_Z + (0, 255, 0, 0),  # Left trigger
            uinput.ABS_RZ + (0, 255, 0, 0),  # Right trigger
            # Standard Xbox buttons
            uinput.BTN_A,
            uinput.BTN_B,
            uinput.BTN_X,
            uinput.BTN_Y,
            uinput.BTN_TL,  # Left bumper
            uinput.BTN_TR,  # Right bumper
            uinput.BTN_SELECT,  # Back
            uinput.BTN_START,  # Start
            uinput.BTN_MODE,  # Guide/Xbox button
            uinput.BTN_THUMBL,  # Left stick click
            uinput.BTN_THUMBR,  # Right stick click
        )

        # Create virtual device with Xbox 360 vendor/product IDs
        self.device = uinput.Device(
            self._events,
            name=device_name,
            vendor=0x045E,  # Microsoft
            product=0x028E,  # Xbox 360 Controller
            version=0x0114,
        )

        self._uinput = uinput
        self._last_action: NDArray[np.float32] | None = None

        # Small delay for device initialization
        time.sleep(0.1)
        logger.info(f"Virtual gamepad '{device_name}' created successfully")

        # Register for kill switch and atexit cleanup
        global _active_gamepad
        _active_gamepad = self
        atexit.register(_atexit_cleanup)
        _start_kill_switch_listener()

    def _emergency_release(self) -> None:
        """Emergency release of all axes and buttons.

        Called by kill switch to ensure drone stops immediately.
        """
        if not hasattr(self, "device") or self.device is None:
            return

        # Zero all axes
        self.device.emit(self._uinput.ABS_X, 0)
        self.device.emit(self._uinput.ABS_Y, 0)
        self.device.emit(self._uinput.ABS_RX, 0)
        self.device.emit(self._uinput.ABS_RY, 0)
        self.device.emit(self._uinput.ABS_Z, 0)
        self.device.emit(self._uinput.ABS_RZ, 0)

        # Release all buttons
        self.device.emit(self._uinput.BTN_A, 0)
        self.device.emit(self._uinput.BTN_B, 0)
        self.device.emit(self._uinput.BTN_X, 0)
        self.device.emit(self._uinput.BTN_Y, 0)
        self.device.emit(self._uinput.BTN_TL, 0)
        self.device.emit(self._uinput.BTN_TR, 0)
        self.device.emit(self._uinput.BTN_SELECT, 0)
        self.device.emit(self._uinput.BTN_START, 0)
        self.device.emit(self._uinput.BTN_MODE, 0)
        self.device.emit(self._uinput.BTN_THUMBL, 0)
        self.device.emit(self._uinput.BTN_THUMBR, 0)

        # Sync to ensure all events are sent
        self.device.syn()
        logger.info("Emergency release: all axes zeroed, all buttons released")

    def send_action(self, action: NDArray[np.float32]) -> None:
        """Send a 4D action vector to the virtual gamepad.

        Args:
            action: Array of shape (4,) with values in [-1, 1]:
                [0] Throttle: +1=full up, -1=full down
                [1] Yaw (ABS_X): -1=left, 1=right
                [2] Pitch (ABS_RY): -1=forward, 1=backward
                [3] Roll (ABS_RX): -1=left, 1=right
        """
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # Scale [-1, 1] to [AXIS_MIN, AXIS_MAX]
        def scale(val: float) -> int:
            return int(val * AXIS_MAX)

        # Send axis values
        # Throttle on left stick Y (inverted: Xbox Y-axis has -1=up, +1=down)
        self.device.emit(self._uinput.ABS_Y, scale(-action[0]))
        # Yaw on left stick X
        self.device.emit(self._uinput.ABS_X, scale(action[1]))
        # Pitch on right stick Y
        self.device.emit(self._uinput.ABS_RY, scale(action[2]))
        # Roll on right stick X
        self.device.emit(self._uinput.ABS_RX, scale(action[3]))

        self._last_action = action.copy()

    def send_neutral(self) -> None:
        """Send neutral (zero) position for all axes."""
        self.send_action(np.zeros(4, dtype=np.float32))

    def press_button(self, button: str, duration: float = 0.1) -> None:
        """Press and release a button.

        Args:
            button: Button name ('start', 'back', 'a', 'b', 'x', 'y').
            duration: How long to hold the button in seconds.
        """
        button_map = {
            "start": self._uinput.BTN_START,
            "back": self._uinput.BTN_SELECT,
            "a": self._uinput.BTN_A,
            "b": self._uinput.BTN_B,
            "x": self._uinput.BTN_X,
            "y": self._uinput.BTN_Y,
            "lb": self._uinput.BTN_TL,
            "rb": self._uinput.BTN_TR,
            "guide": self._uinput.BTN_MODE,
        }

        btn = button_map.get(button.lower())
        if btn is None:
            raise ValueError(f"Unknown button: {button}. Valid: {list(button_map)}")

        self.device.emit(btn, 1)  # Press
        time.sleep(duration)
        self.device.emit(btn, 0)  # Release

    def press_reset_combo(self) -> None:
        """Press B button to recover drone in DCL.

        B = recover drone (resets position)
        Y = restart race (full restart)
        """
        self.press_button("b", duration=0.15)
        logger.debug("Reset button pressed")

    def close(self) -> None:
        """Release the virtual device."""
        if hasattr(self, "device") and self.device is not None:
            self.send_neutral()
            # uinput.Device doesn't have explicit close, but we can
            # help garbage collection
            self.device = None
            logger.info("Virtual gamepad released")

    def __enter__(self) -> "LinuxGamepadHandler":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def last_action(self) -> NDArray[np.float32] | None:
        """Get the last action sent (for debugging)."""
        return self._last_action
