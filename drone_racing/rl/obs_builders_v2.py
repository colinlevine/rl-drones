"""V2 Observation builder using PerceptionModelV2 for 150D hybrid state.

Replaces the V1 obs builder (2080D stacked features) with a compact 150D
hybrid state that includes:
- 6D gate pose
- 6D pose covariance
- 4D corner confidences
- 6D velocity (estimated from pose history)
- 128D latent context

No frame stacking required - temporal info is captured via velocity estimation.
"""

from __future__ import annotations

import logging
import subprocess
import re
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
from PIL import Image

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# V2 Observation dimensions
from drone_racing.models.perception_v2 import HYBRID_STATE_DIM

# V2 uses 384x384 images
IMAGE_SIZE_V2 = 384


def _find_dcl_window() -> dict | None:
    """Find DCL game window using wmctrl.

    Returns:
        Dict with 'id', 'x', 'y', 'width', 'height' or None if not found.
    """
    try:
        result = subprocess.run(
            ["wmctrl", "-l", "-G"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode != 0:
            return None

        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            if re.search(r"\bDCL\b", line, re.IGNORECASE):
                parts = line.split()
                if len(parts) >= 8:
                    return {
                        "id": parts[0],
                        "x": int(parts[2]),
                        "y": int(parts[3]),
                        "width": int(parts[4]),
                        "height": int(parts[5]),
                    }
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


def _focus_window(window_id: str) -> bool:
    """Bring window to foreground using wmctrl."""
    try:
        result = subprocess.run(
            ["wmctrl", "-i", "-a", window_id],
            capture_output=True,
            timeout=1.0,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def _capture_x11_window(window_id: int) -> np.ndarray | None:
    """Capture window contents using X11 (works even when obscured).

    Args:
        window_id: X11 window ID (integer)

    Returns:
        RGB frame as numpy array (without window decorations), or None on failure
    """
    try:
        from Xlib import X, display
        from Xlib.error import BadDrawable, BadMatch
    except ImportError:
        logger.warning("python-xlib not installed: pip install python-xlib")
        return None

    d = None
    try:
        d = display.Display()
        window = d.create_resource_object("window", window_id)
        geom = window.get_geometry()

        # Get frame extents (window decoration sizes)
        frame_extents_atom = d.intern_atom("_NET_FRAME_EXTENTS")
        extents = window.get_full_property(frame_extents_atom, X.AnyPropertyType)
        left = right = top = bottom = 0
        if extents and extents.value:
            left, right, top, bottom = extents.value[:4]

        raw = window.get_image(0, 0, geom.width, geom.height, X.ZPixmap, 0xFFFFFFFF)
        image = np.frombuffer(raw.data, dtype=np.uint8).reshape(
            geom.height, geom.width, 4
        )
        # BGRA -> RGB
        frame = image[:, :, :3][:, :, ::-1].copy()

        # Crop window decorations
        if top > 0 or bottom > 0 or left > 0 or right > 0:
            h, w = frame.shape[:2]
            frame = frame[top : h - bottom if bottom else h, left : w - right if right else w]

        return frame
    except (BadDrawable, BadMatch) as e:
        logger.warning(f"X11 capture failed: {e}")
        return None
    except Exception as e:
        logger.warning(f"X11 capture error: {e}")
        return None
    finally:
        if d is not None:
            d.close()


class PerceptionObsBuilderV2:
    """V2 Observation builder with 150D hybrid state.

    Uses PerceptionModelV2 (ConvNeXt-Nano + corner detection + EPro-PnP)
    to produce a compact hybrid state vector for the mHC policy.

    Key differences from V1:
    - 150D state vs 2080D stacked features
    - No frame stacking - velocity estimated from pose history
    - Full corner detection instead of centroid only
    - Differentiable 6-DoF pose via EPro-PnP
    - 384x384 input resolution (vs 224x224)

    Attributes:
        model: Frozen PerceptionModelV2
        pose_history: Deque of recent poses for velocity estimation
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/best_model_v2.pt",
        device: str = "cuda",
        use_compile: bool = True,
        image_size: int = IMAGE_SIZE_V2,
        velocity_history_len: int = 5,
    ):
        """Initialize V2 observation builder.

        Args:
            checkpoint_path: Path to V2 model checkpoint
            device: Torch device
            use_compile: Use torch.compile optimization
            image_size: Model input size (384 for V2)
            velocity_history_len: Frames for velocity estimation
        """
        self.device = device
        self.image_size = image_size
        self.velocity_history_len = velocity_history_len

        # Validate device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"

        # Load frozen V2 model
        self.model = self._load_model(checkpoint_path, use_compile)

        # Initialize capture
        self._init_capture()

        # Pose history for velocity estimation
        self.pose_history: deque[np.ndarray] = deque(maxlen=velocity_history_len)
        self.timestamp_history: deque[float] = deque(maxlen=velocity_history_len)

        # Cache last corners for reward function (V2 SOTA reward needs corner positions)
        self._last_corners: np.ndarray | None = None  # [4, 2] in [-1, 1]

        # Cache last frame for dark screen detection (crash/respawn)
        self._last_frame: np.ndarray | None = None

        # Track dark state for dark-to-light transition detection
        self._was_dark: bool = False

        # Precompute normalization tensors (ImageNet stats)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(
            1, 3, 1, 1
        )
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(
            1, 3, 1, 1
        )

        logger.info(
            f"PerceptionObsBuilderV2 initialized: device={self.device}, "
            f"obs_dim={HYBRID_STATE_DIM}"
        )

    def _load_model(
        self, checkpoint_path: str | Path, use_compile: bool
    ) -> torch.nn.Module:
        """Load and freeze PerceptionModelV2.

        Args:
            checkpoint_path: Path to checkpoint
            use_compile: Use torch.compile

        Returns:
            Frozen model
        """
        from drone_racing.models.perception_v2 import PerceptionModelV2

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"V2 checkpoint not found: {checkpoint_path}\n"
                "Train V2 perception first or provide valid checkpoint."
            )

        model = PerceptionModelV2(
            pretrained=False,
            image_size=self.image_size,
        )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        # Freeze
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        model.to(self.device)

        # Optimize
        if use_compile and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode="reduce-overhead")
                logger.info("V2 model optimized with torch.compile")
            except Exception as e:
                logger.warning(f"torch.compile failed: {e}")

        logger.info(f"Loaded V2 model from {checkpoint_path}")
        return model

    def _init_capture(self) -> None:
        """Initialize X11 window capture."""
        self._window_id: int | None = None
        self.update_capture_region()

    def update_capture_region(self) -> bool:
        """Find DCL window and store its X11 window ID."""
        window = _find_dcl_window()
        if window is None:
            logger.warning("DCL window not found")
            return False

        # Store window ID for X11 capture (convert hex string to int)
        self._window_id = int(window["id"], 16)
        logger.info(f"X11 window capture: {window['width']}x{window['height']}")
        return True

    def focus_dcl_window(self) -> bool:
        """Focus DCL window."""
        window = _find_dcl_window()
        if window is None:
            return False
        return _focus_window(window["id"])

    def capture_frame(self) -> NDArray[np.uint8] | None:
        """Capture current frame from DCL using X11 (works when obscured)."""
        if self._window_id is None:
            if not self.update_capture_region():
                return None

        return _capture_x11_window(self._window_id)

    def _preprocess_frame(self, frame: NDArray[np.uint8]) -> torch.Tensor:
        """Preprocess frame for V2 model.

        Args:
            frame: RGB [H, W, 3]

        Returns:
            Normalized tensor [1, 3, 384, 384]
        """
        img = Image.fromarray(frame)
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)

        tensor = torch.from_numpy(np.array(img)).float() / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)
        tensor = (tensor - self._mean) / self._std

        return tensor

    def _estimate_velocity(self) -> np.ndarray:
        """Estimate velocity from pose history.

        Uses finite differences on recent poses.

        Returns:
            velocity [6]: (vx, vy, vz, wx, wy, wz) in m/s and rad/s
        """
        if len(self.pose_history) < 2:
            return np.zeros(6, dtype=np.float32)

        # Get recent poses and timestamps
        poses = list(self.pose_history)
        times = list(self.timestamp_history)

        # Use most recent pair
        pose_curr = poses[-1]
        pose_prev = poses[-2]
        dt = times[-1] - times[-2]

        if dt < 1e-6:
            return np.zeros(6, dtype=np.float32)

        # Velocity = (pose_curr - pose_prev) / dt
        velocity = (pose_curr - pose_prev) / dt

        return velocity.astype(np.float32)

    @torch.no_grad()
    def _extract_hybrid_state(
        self, frame: NDArray[np.uint8], timestamp: float
    ) -> NDArray[np.float32]:
        """Extract 150D hybrid state from frame.

        Args:
            frame: RGB [H, W, 3]
            timestamp: Current time in seconds

        Returns:
            state [150]: hybrid state vector
        """
        tensor = self._preprocess_frame(frame)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = self.model(tensor)

        # Extract and sanitize outputs (convert bfloat16 -> float32 for numpy)
        pose = outputs["pose"].squeeze(0).float().cpu().numpy()
        covariance = outputs["covariance"].squeeze(0).float().cpu().numpy()
        corner_conf = outputs["corner_conf"].squeeze(0).float().cpu().numpy()
        latent = outputs["latent"].squeeze(0).float().cpu().numpy()
        corners = outputs["corners"].squeeze(0).float().cpu().numpy()

        # === SANITIZATION ===
        # Clamp pose to reasonable range (prevents NaN/Inf propagation)
        pose = np.clip(pose, -100.0, 100.0)
        pose = np.nan_to_num(pose, nan=0.0, posinf=100.0, neginf=-100.0)

        # Covariance must be positive
        covariance = np.clip(covariance, 1e-6, 100.0)
        covariance = np.nan_to_num(covariance, nan=1.0, posinf=100.0, neginf=1e-6)

        # Corner confidence in [0, 1]
        corner_conf = np.clip(corner_conf, 0.0, 1.0)

        # Corners in [0, 1]
        corners = np.clip(corners, 0.0, 1.0)

        # Latent - just handle NaN/Inf
        latent = np.nan_to_num(latent, nan=0.0, posinf=10.0, neginf=-10.0)
        # === END SANITIZATION ===

        # Cache corners for reward function (normalized to [-1, 1])
        self._last_corners = corners * 2.0 - 1.0  # [0,1] -> [-1,1]

        # Update pose history
        self.pose_history.append(pose)
        self.timestamp_history.append(timestamp)

        # Estimate velocity
        velocity = self._estimate_velocity()

        # Assemble hybrid state
        state = np.concatenate([
            pose,         # [6]
            covariance,   # [6]
            corner_conf,  # [4]
            velocity,     # [6]
            latent,       # [128]
        ])

        return state.astype(np.float32)

    def get_observation(self, timestamp: Optional[float] = None) -> NDArray[np.float32]:
        """Capture frame and return hybrid state.

        Args:
            timestamp: Current time (uses time.time() if None)

        Returns:
            state [150]: hybrid state vector
        """
        import time

        if timestamp is None:
            timestamp = time.time()

        frame = self.capture_frame()
        self._last_frame = frame

        if frame is not None:
            return self._extract_hybrid_state(frame, timestamp)
        else:
            # Return zeros on capture failure
            return np.zeros(HYBRID_STATE_DIM, dtype=np.float32)

    @property
    def last_corners(self) -> np.ndarray | None:
        """Get last detected corners [4, 2] in [-1, 1] for reward function.

        Returns:
            Corner positions or None if no observation has been taken yet.
        """
        return self._last_corners

    def check_episode_reset(self, threshold: float = 15.0) -> tuple[bool, bool]:
        """Detect episode reset by dark-to-light transition.

        Args:
            threshold: Mean pixel value below which entire screen is considered dark.

        Returns:
            (reset_detected, is_currently_dark)
            - reset_detected: True once when screen transitions dark -> light
            - is_currently_dark: True if screen is dark (for throttle control)
        """
        if self._last_frame is None:
            return False, False

        # Check entire screen mean brightness
        screen_mean = self._last_frame.mean()
        is_dark = screen_mean < threshold

        # Detect transition: was dark, now light
        reset_detected = self._was_dark and not is_dark
        if reset_detected:
            self._was_dark = False
        else:
            self._was_dark = is_dark

        return reset_detected, is_dark

    def reset(self) -> None:
        """Reset pose/velocity history on episode reset."""
        self.pose_history.clear()
        self.timestamp_history.clear()
        self._last_corners = None
        self._was_dark = False
        logger.debug("V2 obs builder reset")

    def close(self) -> None:
        """Clean up resources."""
        if hasattr(self, "_sct"):
            self._sct.close()

    def __enter__(self) -> "PerceptionObsBuilderV2":
        return self

    def __exit__(self, *args) -> None:
        self.close()


# Export V2 dimensions for environment
TOTAL_OBS_DIM_V2 = HYBRID_STATE_DIM
