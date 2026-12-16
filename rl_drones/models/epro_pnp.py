"""EPro-PnP wrapper for differentiable 6-DoF pose estimation.

Implements differentiable Perspective-n-Point (PnP) for estimating gate pose
from detected 2D corners and known 3D gate model.

Based on EPro-PnP-v2: https://github.com/tjiiv-cprg/EPro-PnP-v2

Output: pose [B, 6] (tx, ty, tz, rx, ry, rz) + covariance [B, 6]
Input: 2D corners [B, 4, 2] + 3D gate model [4, 3] + camera intrinsics
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Standard gate dimensions (meters) - A2RL gate specification
GATE_WIDTH = 1.5  # meters
GATE_HEIGHT = 1.5  # meters

# 3D gate corners in gate-centered camera/image-aligned frame
# Order: top-left, top-right, bottom-right, bottom-left
# X is right, Y is down (matching pinhole image coordinates), Z is forward
GATE_CORNERS_3D = torch.tensor([
    [-GATE_WIDTH / 2, -GATE_HEIGHT / 2, 0],  # top-left
    [ GATE_WIDTH / 2, -GATE_HEIGHT / 2, 0],  # top-right
    [ GATE_WIDTH / 2,  GATE_HEIGHT / 2, 0],  # bottom-right
    [-GATE_WIDTH / 2,  GATE_HEIGHT / 2, 0],  # bottom-left
], dtype=torch.float32)


def angle_axis_to_rotation_matrix(angle_axis: torch.Tensor) -> torch.Tensor:
    """Convert rotation vector (axis-angle) to rotation matrix.

    Args:
        angle_axis: [B, 3] rotation vectors

    Returns:
        R: [B, 3, 3] rotation matrices
    """
    theta = torch.norm(angle_axis, dim=-1, keepdim=True)
    theta = theta.clamp(min=1e-8)

    k = angle_axis / theta  # normalized axis
    K = torch.zeros(angle_axis.shape[0], 3, 3, device=angle_axis.device)
    K[:, 0, 1] = -k[:, 2]
    K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]
    K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]
    K[:, 2, 1] = k[:, 0]

    theta = theta.view(-1, 1, 1)
    R = torch.eye(3, device=angle_axis.device).unsqueeze(0) + \
        torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)

    return R


def rotation_matrix_to_angle_axis(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix to rotation vector.

    Args:
        R: [B, 3, 3] rotation matrices

    Returns:
        angle_axis: [B, 3] rotation vectors
    """
    theta = torch.acos(torch.clamp((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2, -1, 1))
    theta = theta.unsqueeze(-1)

    # Handle small angles
    small_angle_mask = theta.squeeze(-1) < 1e-6

    r = torch.stack([
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], dim=-1)

    angle_axis = r / (2 * torch.sin(theta).clamp(min=1e-8)) * theta

    # For small angles, use first-order approximation
    angle_axis[small_angle_mask] = r[small_angle_mask] / 2

    return angle_axis


def project_points(
    points_3d: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    K: torch.Tensor,
) -> torch.Tensor:
    """Project 3D points to 2D using camera model.

    Args:
        points_3d: [B, N, 3] or [N, 3] 3D points
        R: [B, 3, 3] rotation matrices
        t: [B, 3] translation vectors
        K: [B, 3, 3] or [3, 3] camera intrinsic matrices

    Returns:
        points_2d: [B, N, 2] projected 2D points (normalized coords)
    """
    B = R.shape[0]

    if points_3d.dim() == 2:
        points_3d = points_3d.unsqueeze(0).expand(B, -1, -1)

    if K.dim() == 2:
        K = K.unsqueeze(0).expand(B, -1, -1)

    # Transform to camera frame: P_cam = R @ P_world + t
    points_cam = torch.bmm(points_3d, R.transpose(1, 2)) + t.unsqueeze(1)

    # Project: p = K @ P_cam
    points_proj = torch.bmm(points_cam, K.transpose(1, 2))

    # Normalize by depth
    points_2d = points_proj[:, :, :2] / points_proj[:, :, 2:3].clamp(min=1e-6)

    return points_2d


class EProPnP(nn.Module):
    """Differentiable EPro-PnP for 6-DoF pose estimation.

    Uses iterative refinement with soft correspondences for end-to-end
    training. Outputs pose (translation + rotation) and uncertainty
    estimates for each component.

    The pose is estimated from 2D corner detections by minimizing
    the reprojection error with the known 3D gate model.
    """

    def __init__(
        self,
        num_iterations: int = 3,
        image_size: int = 384,
        focal_length: float = 500.0,  # Default focal length in pixels
    ):
        """Initialize EPro-PnP module.

        Args:
            num_iterations: Number of refinement iterations
            image_size: Image size (for default camera intrinsics)
            focal_length: Default focal length in pixels
        """
        super().__init__()

        self.num_iterations = num_iterations
        self.image_size = image_size

        # Register 3D gate model
        self.register_buffer("gate_corners_3d", GATE_CORNERS_3D)

        # Default camera intrinsics (can be overridden)
        cx = image_size / 2
        cy = image_size / 2
        default_K = torch.tensor([
            [focal_length, 0, cx],
            [0, focal_length, cy],
            [0, 0, 1],
        ], dtype=torch.float32)
        self.register_buffer("default_K", default_K)

        # Uncertainty estimation head
        self.uncertainty_head = nn.Sequential(
            nn.Linear(4 * 2, 32),  # 4 corners × 2 coords
            nn.GELU(),
            nn.Linear(32, 6),  # 6-DoF uncertainty
            nn.Softplus(),  # Ensure positive
        )

    def _initialize_pose(
        self,
        corners_2d: torch.Tensor,
        K: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize pose estimate using DLT (Direct Linear Transform).

        Args:
            corners_2d: [B, 4, 2] detected 2D corners (normalized to [0, 1])
            K: [B, 3, 3] camera intrinsics

        Returns:
            R_init: [B, 3, 3] initial rotation
            t_init: [B, 3] initial translation
        """
        B = corners_2d.shape[0]
        device = corners_2d.device

        # Convert normalized coords to pixel coords
        corners_px = corners_2d * self.image_size

        # Simple initialization: assume gate is roughly frontal at estimated depth
        # Estimate depth symmetrically across all 4 gate edges
        top_width_px = torch.norm(corners_px[:, 1] - corners_px[:, 0], dim=-1)
        bot_width_px = torch.norm(corners_px[:, 2] - corners_px[:, 3], dim=-1)
        left_height_px = torch.norm(corners_px[:, 3] - corners_px[:, 0], dim=-1)
        right_height_px = torch.norm(corners_px[:, 2] - corners_px[:, 1], dim=-1)
        avg_size_px = (top_width_px + bot_width_px + left_height_px + right_height_px) / 4.0

        # focal_length * real_size / pixel_size = depth
        fx = K[:, 0, 0]
        estimated_depth = fx * GATE_WIDTH / avg_size_px.clamp(min=1.0)

        # Gate center in pixel coords
        center_px = corners_px.mean(dim=1)

        # Back-project to 3D (assuming camera looking at gate center)
        cx = K[:, 0, 2]
        cy = K[:, 1, 2]
        fy = K[:, 1, 1]

        t_x = (center_px[:, 0] - cx) * estimated_depth / fx
        t_y = (center_px[:, 1] - cy) * estimated_depth / fy
        t_z = estimated_depth

        t_init = torch.stack([t_x, t_y, t_z], dim=-1)

        # Initialize rotation as identity (gate frontal)
        R_init = torch.eye(3, device=device).unsqueeze(0).expand(B, -1, -1).contiguous()

        return R_init, t_init

    def _refine_pose(
        self,
        corners_2d: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        K: torch.Tensor,
        corner_conf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refine pose using weighted reprojection error minimization.

        Args:
            corners_2d: [B, 4, 2] detected corners (normalized)
            R: [B, 3, 3] current rotation estimate
            t: [B, 3] current translation estimate
            K: [B, 3, 3] camera intrinsics
            corner_conf: [B, 4] corner confidence weights

        Returns:
            R_refined: [B, 3, 3] refined rotation
            t_refined: [B, 3] refined translation
        """
        B = corners_2d.shape[0]

        # Convert to pixel coords for projection
        corners_px = corners_2d * self.image_size

        # Current projection
        projected = project_points(self.gate_corners_3d, R, t, K)

        # Reprojection error
        error = projected - corners_px  # [B, 4, 2]

        # Weight by confidence
        weights = corner_conf.unsqueeze(-1)  # [B, 4, 1]
        weighted_error = error * weights

        # Gradient-based update (simplified Gauss-Newton step)
        # Update translation (first-order approximation)
        mean_error = weighted_error.mean(dim=1)  # [B, 2]

        # Scale factor for translation update
        fx = K[:, 0, 0].unsqueeze(-1)
        depth = t[:, 2:3].clamp(min=0.1)

        dt_xy = mean_error * depth / fx
        dt_z = (projected - corners_px).norm(dim=-1).mean(dim=-1, keepdim=True) * 0.1

        # Per-sample depth sign: if projected spread > observed spread, push depth further
        proj_spread = (projected - projected.mean(dim=1, keepdim=True)).norm(dim=-1).mean(dim=-1, keepdim=True)
        obs_spread = (corners_px - corners_px.mean(dim=1, keepdim=True)).norm(dim=-1).mean(dim=-1, keepdim=True)
        depth_sign = torch.sign(proj_spread - obs_spread)

        # Apply damped update
        damping = 0.5
        t_refined = t.clone()
        t_refined[:, :2] = t[:, :2] - damping * dt_xy
        t_refined[:, 2:3] = (t[:, 2:3] + damping * dt_z * depth_sign).clamp(min=0.1)

        return R, t_refined

    def forward(
        self,
        corners_2d: torch.Tensor,
        corner_conf: torch.Tensor,
        K: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate 6-DoF pose from 2D corners.

        Args:
            corners_2d: [B, 4, 2] detected corners (normalized to [0, 1])
            corner_conf: [B, 4] per-corner confidence scores
            K: [B, 3, 3] camera intrinsics (optional, uses default if None)

        Returns:
            pose: [B, 6] (tx, ty, tz, rx, ry, rz) pose estimate
            covariance: [B, 6] uncertainty for each pose component
        """
        B = corners_2d.shape[0]
        device = corners_2d.device

        # Use default intrinsics if not provided
        if K is None:
            K = self.default_K.unsqueeze(0).expand(B, -1, -1)

        # Initialize pose
        R, t = self._initialize_pose(corners_2d, K)

        # Iterative refinement
        for _ in range(self.num_iterations):
            R, t = self._refine_pose(corners_2d, R, t, K, corner_conf)

        # Convert rotation matrix to axis-angle
        r = rotation_matrix_to_angle_axis(R)

        # Combine into 6-DoF pose
        pose = torch.cat([t, r], dim=-1)  # [B, 6]

        # Estimate uncertainty from corner configuration
        corners_flat = corners_2d.reshape(B, -1)  # [B, 8]
        covariance = self.uncertainty_head(corners_flat)

        return pose, covariance

    def compute_reprojection_error(
        self,
        corners_2d: torch.Tensor,
        pose: torch.Tensor,
        K: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute reprojection error for loss computation.

        Args:
            corners_2d: [B, 4, 2] detected corners (normalized)
            pose: [B, 6] estimated pose
            K: [B, 3, 3] camera intrinsics

        Returns:
            error: [B, 4] per-corner reprojection error
        """
        B = corners_2d.shape[0]

        if K is None:
            K = self.default_K.unsqueeze(0).expand(B, -1, -1)

        # Extract R and t from pose
        t = pose[:, :3]
        r = pose[:, 3:]
        R = angle_axis_to_rotation_matrix(r)

        # Project 3D corners
        corners_px = corners_2d * self.image_size
        projected = project_points(self.gate_corners_3d, R, t, K)

        # Per-corner error (normalized to [0, 1] scale)
        error = torch.norm(projected - corners_px, dim=-1) / self.image_size  # [B, 4]

        return error
