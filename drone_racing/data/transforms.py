"""Image augmentation transforms for drone racing."""

from typing import Optional

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T

from .calibration import CameraCalibration


class UndistortTransform:
    """Lens undistortion transform using precomputed remap tables.

    Uses cv2.initUndistortRectifyMap to precompute the undistortion maps
    for efficient per-frame remapping. This should be applied BEFORE
    other image transforms.

    Supports both standard (radial-tangential) and fisheye (equidistant) models.
    """

    def __init__(
        self,
        K: np.ndarray,
        D: np.ndarray,
        image_size: tuple[int, int],
        alpha: float = 0.0,
        fisheye: bool = False,
    ):
        """Initialize undistortion transform.

        Args:
            K: 3x3 camera intrinsic matrix
            D: Distortion coefficients [k1, k2, p1, p2] or [k1, k2, k3, k4] for fisheye
            image_size: Image size (width, height)
            alpha: Free scaling parameter (0=no black pixels, 1=retain all pixels)
            fisheye: Whether to use fisheye (equidistant) distortion model
        """
        self.K = K.astype(np.float64)
        self.D = D.astype(np.float64)
        self.image_size = image_size
        self.alpha = alpha
        self.fisheye = fisheye

        if fisheye:
            # Fisheye model uses cv2.fisheye functions
            # Balance parameter: 0=all valid pixels, 1=all source pixels
            self.new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                self.K, self.D, image_size, np.eye(3), balance=alpha
            )
            self.roi = (0, 0, image_size[0], image_size[1])

            # Precompute fisheye undistortion maps
            self.map_x, self.map_y = cv2.fisheye.initUndistortRectifyMap(
                self.K,
                self.D,
                np.eye(3),  # No rectification
                self.new_K,
                image_size,
                cv2.CV_32FC1,
            )
        else:
            # Standard radial-tangential model
            # Compute optimal new camera matrix
            # alpha=0: all pixels valid, some cropping
            # alpha=1: all source pixels retained, may have black borders
            self.new_K, self.roi = cv2.getOptimalNewCameraMatrix(
                self.K, self.D, image_size, alpha, image_size
            )

            # Precompute undistortion maps for fast remapping
            self.map_x, self.map_y = cv2.initUndistortRectifyMap(
                self.K,
                self.D,
                None,  # No rectification matrix
                self.new_K,
                image_size,
                cv2.CV_32FC1,  # Output map type
            )

    @classmethod
    def from_calibration(
        cls,
        calibration: CameraCalibration,
        alpha: float = 0.0,
        fisheye: bool | None = None,
    ) -> "UndistortTransform":
        """Create transform from CameraCalibration dataclass.

        Args:
            calibration: CameraCalibration instance
            alpha: Free scaling parameter
            fisheye: Whether to use fisheye distortion model. If None (default),
                     auto-detects from calibration.distortion_model.

        Returns:
            Initialized UndistortTransform
        """
        # Auto-detect fisheye from calibration if not explicitly specified
        if fisheye is None:
            fisheye = getattr(calibration, "distortion_model", "radtan") == "equidistant"

        return cls(
            K=calibration.K,
            D=calibration.D,
            image_size=calibration.resolution,
            alpha=alpha,
            fisheye=fisheye,
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        """Apply undistortion to a PIL Image.

        Args:
            image: Input PIL Image (distorted)

        Returns:
            Undistorted PIL Image
        """
        # Convert PIL to numpy array
        img_array = np.array(image)

        # Apply remapping (much faster than cv2.undistort)
        undistorted = cv2.remap(
            img_array,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Convert back to PIL
        return Image.fromarray(undistorted)

    def __repr__(self) -> str:
        return (
            f"UndistortTransform(image_size={self.image_size}, alpha={self.alpha})"
        )


def get_train_transforms(
    image_size: int = 224,
    color_jitter: float = 0.2,
    random_crop: bool = True,
    undistort_transform: Optional[UndistortTransform] = None,
) -> T.Compose:
    """Get training augmentation pipeline.

    Args:
        image_size: Target image size (square)
        color_jitter: Color jitter strength (0 to disable)
        random_crop: Whether to use random resized crop vs center crop
        undistort_transform: Optional undistortion transform (applied first)

    Returns:
        Composed transform pipeline
    """
    transform_list = []

    # Undistortion must be applied FIRST (before any other transforms)
    if undistort_transform is not None:
        transform_list.append(undistort_transform)

    # Spatial transforms
    if random_crop:
        transform_list.append(
            T.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
                interpolation=T.InterpolationMode.BILINEAR,
            )
        )
    else:
        transform_list.extend([
            T.Resize(int(image_size * 1.1)),
            T.CenterCrop(image_size),
        ])

    # Color augmentation
    if color_jitter > 0:
        transform_list.append(
            T.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=color_jitter * 0.5,  # Hue is more sensitive
            )
        )

    # Random grayscale (small probability)
    transform_list.append(T.RandomGrayscale(p=0.05))

    # Gaussian blur (motion blur approximation)
    transform_list.append(
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.2)
    )

    # Convert to tensor and normalize
    transform_list.extend([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet stats
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return T.Compose(transform_list)


def get_val_transforms(
    image_size: int = 224,
    undistort_transform: Optional[UndistortTransform] = None,
) -> T.Compose:
    """Get validation/inference transform pipeline.

    Args:
        image_size: Target image size (square)
        undistort_transform: Optional undistortion transform (applied first)

    Returns:
        Composed transform pipeline
    """
    transform_list = []

    # Undistortion must be applied FIRST
    if undistort_transform is not None:
        transform_list.append(undistort_transform)

    transform_list.extend([
        T.Resize(int(image_size * 1.1)),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return T.Compose(transform_list)


class PairedTransform:
    """Apply consistent transforms to image pairs.

    For self-supervised learning where we need consistent spatial
    transforms between consecutive frames, but independent color augmentation.
    """

    def __init__(
        self,
        image_size: int = 224,
        color_jitter: float = 0.2,
        random_crop: bool = True,
    ):
        """Initialize paired transform.

        Args:
            image_size: Target image size
            color_jitter: Color jitter strength
            random_crop: Whether to use random crop
        """
        self.image_size = image_size

        # Spatial transform (applied consistently)
        if random_crop:
            self.spatial = T.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
            )
        else:
            self.spatial = T.Compose([
                T.Resize(int(image_size * 1.1)),
                T.CenterCrop(image_size),
            ])

        # Color transform (applied independently)
        self.color = T.Compose([
            T.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=color_jitter * 0.5,
            ) if color_jitter > 0 else T.Lambda(lambda x: x),
            T.RandomGrayscale(p=0.05),
        ])

        # Final conversion
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(
        self,
        img1,
        img2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply transforms to image pair.

        Args:
            img1: First PIL image
            img2: Second PIL image

        Returns:
            Tuple of transformed tensors
        """
        # Get consistent spatial transform parameters
        # By setting the same random state, we get the same crop
        state = torch.get_rng_state()

        torch.set_rng_state(state)
        img1 = self.spatial(img1)
        torch.set_rng_state(state)
        img2 = self.spatial(img2)

        # Apply independent color augmentation
        img1 = self.color(img1)
        img2 = self.color(img2)

        # Convert to tensors
        return self.to_tensor(img1), self.to_tensor(img2)


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Denormalize a tensor for visualization.

    Args:
        tensor: Normalized tensor [C, H, W] or [B, C, H, W]

    Returns:
        Denormalized tensor with values in [0, 1]
    """
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])

    if tensor.dim() == 4:
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    else:
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)

    return tensor * std.to(tensor.device) + mean.to(tensor.device)
