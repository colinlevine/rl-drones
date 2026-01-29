"""V2 Perception Training Pipeline.

Multi-task training for PerceptionModelV2 with:
- Corner regression loss (MSE, visibility-weighted)
- EPro-PnP pose loss (smooth L1 on reprojection error)
- Confidence calibration loss (BCE on corner detection)
- Latent regularization (variance maximization)

The V2 model learns to detect gate corners, estimate 6-DoF pose,
and produce a latent context embedding for the RL policy.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from drone_racing.models.perception_v2 import PerceptionModelV2

logger = logging.getLogger(__name__)


@dataclass
class V2TrainingConfig:
    """Configuration for V2 perception training."""

    # Model
    pretrained_backbone: bool = True
    image_size: int = 384
    latent_dim: int = 128

    # Training
    epochs: int = 50
    batch_size: int = 16  # Smaller due to larger images
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    warmup_epochs: int = 5

    # Loss weights
    corner_loss_weight: float = 1.0
    pose_loss_weight: float = 0.5
    conf_loss_weight: float = 0.2
    latent_reg_weight: float = 0.1

    # Early stopping
    early_stopping_patience: int = 10

    # Checkpoints
    checkpoint_dir: str = "checkpoints"
    save_interval: int = 5

    # Hardware
    device: str = "cuda"
    mixed_precision: bool = True
    num_workers: int = 4


def corner_regression_loss(
    pred_corners: torch.Tensor,
    gt_corners: torch.Tensor,
    visibility: torch.Tensor,
) -> torch.Tensor:
    """Visibility-weighted corner regression loss.

    Args:
        pred_corners: [B, 4, 2] predicted corners
        gt_corners: [B, 4, 2] ground truth corners
        visibility: [B, 4] per-corner visibility flags

    Returns:
        Scalar loss value
    """
    # MSE per corner
    corner_error = F.mse_loss(pred_corners, gt_corners, reduction="none")  # [B, 4, 2]
    corner_error = corner_error.sum(dim=-1)  # [B, 4]

    # Weight by visibility
    weighted_error = corner_error * visibility

    # Mean over visible corners
    num_visible = visibility.sum() + 1e-6
    loss = weighted_error.sum() / num_visible

    return loss


def pose_reprojection_loss(
    model: PerceptionModelV2,
    pred_corners: torch.Tensor,
    pred_pose: torch.Tensor,
    gt_corners: torch.Tensor,
    visibility: torch.Tensor,
    K: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reprojection error loss for pose estimation.

    Computes the error between predicted corners and corners reprojected
    from the estimated pose.

    Args:
        model: PerceptionModelV2 instance (for EPro-PnP access)
        pred_corners: [B, 4, 2] predicted corners
        pred_pose: [B, 6] predicted pose
        gt_corners: [B, 4, 2] ground truth corners
        visibility: [B, 4] visibility flags
        K: [B, 3, 3] camera intrinsics (optional)

    Returns:
        Scalar loss value
    """
    # Get reprojection error from EPro-PnP
    reproj_error = model.epro_pnp.compute_reprojection_error(
        gt_corners, pred_pose, K
    )  # [B, 4]

    # Weight by visibility
    weighted_error = reproj_error * visibility

    # Smooth L1 loss
    loss = F.smooth_l1_loss(
        weighted_error,
        torch.zeros_like(weighted_error),
        reduction="sum",
    )

    num_visible = visibility.sum() + 1e-6
    return loss / num_visible


def confidence_calibration_loss(
    pred_conf: torch.Tensor,
    visibility: torch.Tensor,
) -> torch.Tensor:
    """BCE loss for corner confidence calibration.

    Trains confidence to predict corner visibility.

    Args:
        pred_conf: [B, 4] predicted confidences
        visibility: [B, 4] ground truth visibility

    Returns:
        Scalar loss value
    """
    return F.binary_cross_entropy(pred_conf, visibility)


def latent_regularization_loss(latent: torch.Tensor) -> torch.Tensor:
    """Variance maximization regularizer for latent space.

    Encourages the latent representation to use its full capacity
    by maximizing variance across the batch.

    Args:
        latent: [B, 128] latent context vectors

    Returns:
        Scalar loss value (negative, to be minimized)
    """
    # Compute variance across batch for each dimension
    var = latent.var(dim=0)  # [128]

    # We want to maximize variance, so minimize negative variance
    # Also add small term to prevent collapse
    loss = -var.mean() + 0.01 * F.mse_loss(latent.mean(dim=0), torch.zeros_like(latent[0]))

    return loss


class PerceptionTrainerV2:
    """V2 Perception Model Trainer.

    Trains PerceptionModelV2 with multi-task losses for corner detection,
    pose estimation, confidence calibration, and latent regularization.
    """

    def __init__(
        self,
        model: PerceptionModelV2,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[V2TrainingConfig] = None,
    ):
        """Initialize trainer.

        Args:
            model: PerceptionModelV2 instance
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            config: Training configuration
        """
        self.config = config or V2TrainingConfig()
        self.model = model.to(self.config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Learning rate scheduler with warmup
        total_steps = len(train_loader) * self.config.epochs
        warmup_steps = len(train_loader) * self.config.warmup_epochs

        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + np.cos(np.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda
        )

        # Mixed precision
        self.scaler = torch.amp.GradScaler(
            enabled=self.config.mixed_precision
        )

        # History tracking
        self.history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "corner_loss": [],
            "pose_loss": [],
            "conf_loss": [],
            "latent_loss": [],
            "lr": [],
        }

        # Best model tracking
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        # Checkpoint directory
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Dict with loss values
        """
        self.model.train()
        total_loss = 0.0
        total_corner = 0.0
        total_pose = 0.0
        total_conf = 0.0
        total_latent = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        for batch in pbar:
            # Move to device
            images = batch["image"].to(self.config.device)
            gt_corners = batch["gate_corners"].to(self.config.device)
            visibility = batch["corner_visibility"].to(self.config.device)

            # Forward pass with mixed precision
            with torch.amp.autocast(
                device_type="cuda",
                enabled=self.config.mixed_precision,
            ):
                outputs = self.model(images)

                # Corner loss
                corner_loss = corner_regression_loss(
                    outputs["corners"],
                    gt_corners,
                    visibility,
                )

                # Pose loss (only for samples with visible corners)
                has_visible = visibility.sum(dim=1) > 0
                if has_visible.any():
                    pose_loss = pose_reprojection_loss(
                        self.model,
                        outputs["corners"][has_visible],
                        outputs["pose"][has_visible],
                        gt_corners[has_visible],
                        visibility[has_visible],
                    )
                else:
                    pose_loss = torch.tensor(0.0, device=self.config.device)

                # Confidence loss
                conf_loss = confidence_calibration_loss(
                    outputs["corner_conf"],
                    visibility,
                )

                # Latent regularization
                latent_loss = latent_regularization_loss(outputs["latent"])

                # Total loss
                loss = (
                    self.config.corner_loss_weight * corner_loss
                    + self.config.pose_loss_weight * pose_loss
                    + self.config.conf_loss_weight * conf_loss
                    + self.config.latent_reg_weight * latent_loss
                )

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Track losses
            total_loss += loss.item()
            total_corner += corner_loss.item()
            total_pose += pose_loss.item()
            total_conf += conf_loss.item()
            total_latent += latent_loss.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "corner": f"{corner_loss.item():.4f}",
            })

        n_batches = len(self.train_loader)
        return {
            "loss": total_loss / n_batches,
            "corner": total_corner / n_batches,
            "pose": total_pose / n_batches,
            "conf": total_conf / n_batches,
            "latent": total_latent / n_batches,
        }

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Run validation.

        Returns:
            Dict with validation loss values
        """
        if self.val_loader is None:
            return {"loss": 0.0}

        self.model.eval()
        total_loss = 0.0
        total_corner = 0.0

        for batch in self.val_loader:
            images = batch["image"].to(self.config.device)
            gt_corners = batch["gate_corners"].to(self.config.device)
            visibility = batch["corner_visibility"].to(self.config.device)

            outputs = self.model(images)

            corner_loss = corner_regression_loss(
                outputs["corners"],
                gt_corners,
                visibility,
            )

            total_loss += corner_loss.item()
            total_corner += corner_loss.item()

        n_batches = len(self.val_loader)
        return {
            "loss": total_loss / n_batches,
            "corner": total_corner / n_batches,
        }

    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint.

        Args:
            epoch: Current epoch
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        # Save periodic checkpoint
        path = self.checkpoint_dir / f"checkpoint_v2_epoch_{epoch+1}.pt"
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model_v2.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model to {best_path}")

    def train(self) -> pd.DataFrame:
        """Run full training loop.

        Returns:
            DataFrame with training history
        """
        logger.info(f"Starting V2 training for {self.config.epochs} epochs")
        logger.info(f"Device: {self.config.device}")
        logger.info(f"Mixed precision: {self.config.mixed_precision}")

        start_time = time.time()

        for epoch in range(self.config.epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["corner_loss"].append(train_metrics["corner"])
            self.history["pose_loss"].append(train_metrics["pose"])
            self.history["conf_loss"].append(train_metrics["conf"])
            self.history["latent_loss"].append(train_metrics["latent"])
            self.history["lr"].append(self.scheduler.get_last_lr()[0])

            # Validate
            val_metrics = self.validate()
            self.history["val_loss"].append(val_metrics["loss"])

            # Log
            logger.info(
                f"Epoch {epoch+1}/{self.config.epochs} - "
                f"train_loss: {train_metrics['loss']:.4f}, "
                f"val_loss: {val_metrics['loss']:.4f}, "
                f"corner: {train_metrics['corner']:.4f}"
            )

            # Check for best model
            is_best = val_metrics["loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics["loss"]
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # Save checkpoint
            if (epoch + 1) % self.config.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, is_best)

            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        elapsed = time.time() - start_time
        logger.info(f"Training completed in {elapsed/60:.1f} minutes")
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")

        return self.get_history_df()

    def get_history_df(self) -> pd.DataFrame:
        """Get training history as DataFrame."""
        return pd.DataFrame(self.history)


def train_perception_v2(
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    config: Optional[V2TrainingConfig] = None,
) -> tuple[PerceptionModelV2, pd.DataFrame]:
    """Train V2 perception model.

    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration

    Returns:
        Tuple of (trained model, training history DataFrame)
    """
    config = config or V2TrainingConfig()

    # Create model
    model = PerceptionModelV2(
        pretrained=config.pretrained_backbone,
        image_size=config.image_size,
        latent_dim=config.latent_dim,
    )

    # Create trainer
    trainer = PerceptionTrainerV2(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
    )

    # Train
    history = trainer.train()

    return model, history
