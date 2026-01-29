"""Observation builder with Linux-optimized screen capture and frozen perception model.

Captures DCL game window and extracts observation vectors using the frozen
Phase 1 PerceptionModel (backbone + pose_head + gate_head).

Requirements:
    sudo apt install wmctrl xdotool
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Observation dimensions
FEATURE_DIM = 512  # ResNet-18 backbone features
POSE_DIM = 6  # 6-DoF delta pose (tx, ty, tz, rx, ry, rz)
GATE_DIM = 2  # Gate centroid (cx, cy)
SINGLE_OBS_DIM = FEATURE_DIM + POSE_DIM + GATE_DIM  # 520
FRAME_STACK = 4  # Number of frames to stack
TOTAL_OBS_DIM = SINGLE_OBS_DIM * FRAME_STACK  # 2080

# Default image size for model input
IMAGE_SIZE = 224


def _find_dcl_window() -> dict | None:
    """Find DCL game window using wmctrl.

    Returns:
        Dict with 'id', 'x', 'y', 'width', 'height' or None if not found.
    """
    try:
        # List windows with geometry
        result = subprocess.run(
            ["wmctrl", "-l", "-G"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode != 0:
            logger.warning("wmctrl failed. Is it installed? sudo apt install wmctrl")
            return None

        # Parse output: ID DESKTOP X Y W H HOST TITLE
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            # Match DCL window titles (DCL, DCL-The Game, etc.)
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
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Window detection failed: {e}")

    return None


def _focus_window(window_id: str) -> bool:
    """Bring window to foreground using wmctrl.

    Args:
        window_id: Window ID from wmctrl (hex format).

    Returns:
        True if successful.
    """
    try:
        result = subprocess.run(
            ["wmctrl", "-i", "-a", window_id],
            capture_output=True,
            timeout=1.0,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


class PerceptionObsBuilder:
    """Builds observation vectors from DCL screen captures.

    Uses mss for fast X11 screen capture and a frozen PerceptionModel
    to extract features, pose estimates, and gate centroids.

    Observation vector (2080D):
        - 4 stacked frames, each 520D:
            - 512D visual features from backbone
            - 6D delta pose prediction (tx, ty, tz, rx, ry, rz)
            - 2D gate centroid prediction (cx, cy in [0, 1])

    Attributes:
        model: Frozen PerceptionModel.
        frame_buffer: Deque of last 4 observation vectors.
        capture_region: Dict with screen capture bounds.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/best_model.pt",
        device: str = "cuda",
        use_compile: bool = True,
        image_size: int = IMAGE_SIZE,
    ):
        """Initialize observation builder.

        Args:
            checkpoint_path: Path to Phase 1 model checkpoint.
            device: Torch device ('cuda' or 'cpu').
            use_compile: Whether to use torch.compile for optimization.
            image_size: Input image size for the model.

        Raises:
            FileNotFoundError: If checkpoint doesn't exist.
            RuntimeError: If CUDA is requested but unavailable.
        """
        self.device = device
        self.image_size = image_size

        # Validate device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"

        # Load frozen perception model
        self.model = self._load_model(checkpoint_path, use_compile)

        # Initialize screen capture
        self._init_capture()

        # Frame buffer for temporal stacking
        self.frame_buffer: deque[NDArray[np.float32]] = deque(
            maxlen=FRAME_STACK
        )
        self._fill_buffer_with_zeros()

        # Precompute normalization tensors (ImageNet stats)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(
            1, 3, 1, 1
        )
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(
            1, 3, 1, 1
        )

        logger.info(
            f"PerceptionObsBuilder initialized: device={self.device}, "
            f"obs_dim={TOTAL_OBS_DIM}"
        )

    def _load_model(
        self, checkpoint_path: str | Path, use_compile: bool
    ) -> nn.Module:
        """Load and freeze the Phase 1 PerceptionModel.

        Args:
            checkpoint_path: Path to checkpoint file.
            use_compile: Whether to apply torch.compile.

        Returns:
            Frozen model ready for inference.
        """
        from drone_racing.models.backbone import PerceptionModel

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                "Train Phase 1 first: python -m scripts.train_perception"
            )

        # Create model with gate head enabled (required for centroid obs)
        model = PerceptionModel(
            arch="resnet18",
            pretrained=False,  # We load trained weights
            enable_gate_head=True,  # Required for centroid observations
        )

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            # Direct state dict
            model.load_state_dict(checkpoint)

        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        model.to(self.device)

        # Optimize with torch.compile (PyTorch 2.x)
        if use_compile and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode="reduce-overhead")
                logger.info("Model optimized with torch.compile")
            except Exception as e:
                logger.warning(f"torch.compile failed, using eager mode: {e}")

        logger.info(f"Loaded Phase 1 model from {checkpoint_path}")
        return model

    def _init_capture(self) -> None:
        """Initialize screen capture with mss."""
        try:
            import mss
        except ImportError as e:
            raise ImportError("mss not installed. Run: pip install mss") from e

        self._sct = mss.mss()
        self.capture_region: dict | None = None

        # Try to find DCL window
        self.update_capture_region()

    def update_capture_region(self) -> bool:
        """Update capture region to current DCL window position.

        Returns:
            True if DCL window found and region updated.
        """
        window = _find_dcl_window()
        if window is None:
            logger.warning(
                "DCL window not found. Launch DCL via Steam before training."
            )
            return False

        self.capture_region = {
            "left": window["x"],
            "top": window["y"],
            "width": window["width"],
            "height": window["height"],
        }
        logger.info(
            f"Capture region updated: {window['width']}x{window['height']} "
            f"at ({window['x']}, {window['y']})"
        )
        return True

    def focus_dcl_window(self) -> bool:
        """Bring DCL window to foreground.

        Returns:
            True if successful.
        """
        window = _find_dcl_window()
        if window is None:
            return False
        return _focus_window(window["id"])

    def _fill_buffer_with_zeros(self) -> None:
        """Fill frame buffer with zero vectors."""
        zero_obs = np.zeros(SINGLE_OBS_DIM, dtype=np.float32)
        for _ in range(FRAME_STACK):
            self.frame_buffer.append(zero_obs)

    def capture_frame(self) -> NDArray[np.uint8] | None:
        """Capture current frame from DCL window.

        Returns:
            RGB numpy array of shape (H, W, 3) or None if capture failed.
        """
        if self.capture_region is None:
            if not self.update_capture_region():
                return None

        try:
            screenshot = self._sct.grab(self.capture_region)
            # Convert BGRA to RGB
            frame = np.array(screenshot)[:, :, :3][:, :, ::-1].copy()
            return frame
        except Exception as e:
            logger.warning(f"Screen capture failed: {e}")
            return None

    def _preprocess_frame(self, frame: NDArray[np.uint8]) -> torch.Tensor:
        """Preprocess frame for model input.

        Args:
            frame: RGB array of shape (H, W, 3).

        Returns:
            Normalized tensor of shape (1, 3, image_size, image_size).
        """
        # Resize to model input size
        img = Image.fromarray(frame)
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)

        # Convert to tensor [0, 1]
        tensor = torch.from_numpy(np.array(img)).float() / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        tensor = tensor.to(self.device)

        # Normalize with ImageNet stats
        tensor = (tensor - self._mean) / self._std

        return tensor

    @torch.no_grad()
    def _extract_features(self, frame: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Extract 520D observation from a single frame.

        Args:
            frame: RGB array of shape (H, W, 3).

        Returns:
            Observation vector of shape (520,):
                [0:512] - backbone features
                [512:518] - delta pose (tx, ty, tz, rx, ry, rz)
                [518:520] - gate centroid (cx, cy)
        """
        # Preprocess
        tensor = self._preprocess_frame(frame)

        # Extract backbone features
        features = self.model.backbone(tensor)  # (1, 512)

        # Get head predictions
        delta_pose = self.model.pose_head(features)  # (1, 6)
        gate_centroid = self.model.gate_head(features)  # (1, 2)

        # Concatenate all components
        obs = torch.cat([features, delta_pose, gate_centroid], dim=1)  # (1, 520)

        return obs.squeeze(0).cpu().numpy()

    def get_observation(self) -> NDArray[np.float32]:
        """Capture frame and return stacked observation.

        Returns:
            Observation vector of shape (2080,) - 4 stacked 520D frames.
        """
        frame = self.capture_frame()

        if frame is not None:
            obs = self._extract_features(frame)
            self.frame_buffer.append(obs)
        # else: keep previous observations (frame drop resilience)

        # Stack all frames
        stacked = np.concatenate(list(self.frame_buffer), axis=0)
        return stacked

    def reset(self) -> None:
        """Reset frame buffer (call on episode reset)."""
        self._fill_buffer_with_zeros()
        logger.debug("Frame buffer reset")

    def get_last_single_obs(self) -> NDArray[np.float32]:
        """Get the most recent single-frame observation (520D).

        Useful for reward computation that needs current frame features.

        Returns:
            Most recent observation vector (520,).
        """
        return self.frame_buffer[-1].copy()

    def close(self) -> None:
        """Clean up resources."""
        if hasattr(self, "_sct"):
            self._sct.close()

    def __enter__(self) -> "PerceptionObsBuilder":
        return self

    def __exit__(self, *args) -> None:
        self.close()
