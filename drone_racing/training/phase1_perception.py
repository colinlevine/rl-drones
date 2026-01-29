"""Phase 1: Self-supervised perception pretraining.

Trains the visual backbone to predict delta-pose between consecutive frames.
Uses mixed precision training for RTX 4070 Tensor Cores.
"""

from pathlib import Path
from typing import Optional
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from tqdm import tqdm

from ..models.backbone import PerceptionModel, BackboneArch
from ..data.base import DroneSample, collate_drone_samples
from ..data.euroc import EuRoCDataset
from ..data.uzh_fpv import UZHFPVDataset
from ..data.tii_racing import TIIRacingDataset
from ..data.transforms import get_train_transforms, get_val_transforms, UndistortTransform


class PerceptionTrainer:
    """Trainer for Phase 1 perception pretraining."""

    def __init__(
        self,
        model: PerceptionModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 5,
        total_epochs: int = 50,
        device: str = "cuda",
        mixed_precision: bool = True,
        checkpoint_dir: str = "checkpoints",
        log_interval: int = 100,
        gate_loss_weight: float = 0.5,
    ):
        """Initialize trainer.

        Args:
            model: PerceptionModel to train
            train_loader: Training data loader
            val_loader: Optional validation data loader
            learning_rate: Initial learning rate
            weight_decay: AdamW weight decay
            warmup_epochs: Number of warmup epochs
            total_epochs: Total training epochs
            device: Device to train on
            mixed_precision: Whether to use FP16 mixed precision
            checkpoint_dir: Directory for saving checkpoints
            log_interval: Log every N batches
            gate_loss_weight: Weight for gate centroid loss (multi-task learning)
        """
        self.gate_loss_weight = gate_loss_weight
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.mixed_precision = mixed_precision
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = log_interval

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Learning rate scheduler with warmup
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs * len(train_loader),
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=(total_epochs - warmup_epochs) * len(train_loader),
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs * len(train_loader)],
        )

        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler("cuda") if mixed_precision else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        # History tracking for notebook-friendly plotting
        self.history: list[dict] = []

    def train_epoch(self) -> dict:
        """Train for one epoch.

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        total_pose_loss = 0.0
        total_gate_loss = 0.0
        num_batches = 0
        num_gate_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch["image"].to(self.device)
            delta_pose_gt = batch["delta_pose"].to(self.device)
            gate_visible = batch["gate_visible"].to(self.device)
            gate_centroid_gt = batch["gate_centroid"].to(self.device)

            # Forward pass with mixed precision
            self.optimizer.zero_grad()

            if self.mixed_precision:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(images)
                    delta_pose_pred = outputs["delta_pose"]
                    pose_loss = F.smooth_l1_loss(delta_pose_pred, delta_pose_gt)

                    # Gate loss (only when labels available)
                    loss = pose_loss
                    gate_loss = None
                    if self.model.gate_head is not None and gate_visible.any():
                        gate_mask = gate_visible
                        gate_pred = outputs["gate_centroid"][gate_mask]
                        gate_gt = gate_centroid_gt[gate_mask]
                        gate_loss = F.mse_loss(gate_pred, gate_gt)
                        loss = pose_loss + self.gate_loss_weight * gate_loss

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                delta_pose_pred = outputs["delta_pose"]
                pose_loss = F.smooth_l1_loss(delta_pose_pred, delta_pose_gt)

                # Gate loss (only when labels available)
                loss = pose_loss
                gate_loss = None
                if self.model.gate_head is not None and gate_visible.any():
                    gate_mask = gate_visible
                    gate_pred = outputs["gate_centroid"][gate_mask]
                    gate_gt = gate_centroid_gt[gate_mask]
                    gate_loss = F.mse_loss(gate_pred, gate_gt)
                    loss = pose_loss + self.gate_loss_weight * gate_loss

                loss.backward()
                self.optimizer.step()

            self.scheduler.step()

            # Track metrics
            total_loss += loss.item()
            total_pose_loss += pose_loss.item()
            if gate_loss is not None:
                total_gate_loss += gate_loss.item()
                num_gate_batches += 1
            num_batches += 1
            self.global_step += 1

            # Update progress bar
            if batch_idx % self.log_interval == 0:
                postfix = {
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                }
                if gate_loss is not None:
                    postfix["gate"] = f"{gate_loss.item():.4f}"
                pbar.set_postfix(postfix)

        metrics = {
            "train_loss": total_loss / num_batches,
            "train_pose_loss": total_pose_loss / num_batches,
        }
        if num_gate_batches > 0:
            metrics["train_gate_loss"] = total_gate_loss / num_gate_batches

        return metrics

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation.

        Returns:
            Dictionary with validation metrics
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_trans_error = 0.0
        total_rot_error = 0.0
        total_gate_loss = 0.0
        num_batches = 0
        num_gate_batches = 0

        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch["image"].to(self.device)
            delta_pose_gt = batch["delta_pose"].to(self.device)
            gate_visible = batch["gate_visible"].to(self.device)
            gate_centroid_gt = batch["gate_centroid"].to(self.device)

            if self.mixed_precision:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(images)
            else:
                outputs = self.model(images)

            delta_pose_pred = outputs["delta_pose"]
            loss = F.smooth_l1_loss(delta_pose_pred, delta_pose_gt)
            total_loss += loss.item()

            # Compute translation and rotation errors separately
            trans_error = torch.norm(
                delta_pose_pred[:, :3] - delta_pose_gt[:, :3], dim=1
            ).mean()
            rot_error = torch.norm(
                delta_pose_pred[:, 3:] - delta_pose_gt[:, 3:], dim=1
            ).mean()

            total_trans_error += trans_error.item()
            total_rot_error += rot_error.item()

            # Gate error if available
            if self.model.gate_head is not None and gate_visible.any():
                gate_mask = gate_visible
                gate_pred = outputs["gate_centroid"][gate_mask]
                gate_gt = gate_centroid_gt[gate_mask]
                gate_loss = F.mse_loss(gate_pred, gate_gt)
                total_gate_loss += gate_loss.item()
                num_gate_batches += 1

            num_batches += 1

        metrics = {
            "val_loss": total_loss / num_batches,
            "val_trans_error": total_trans_error / num_batches,
            "val_rot_error": total_rot_error / num_batches,
        }
        if num_gate_batches > 0:
            metrics["val_gate_loss"] = total_gate_loss / num_gate_batches

        return metrics

    def train_one_epoch(self, epoch: int) -> dict:
        """Run a single training epoch and validation.

        Args:
            epoch: Current epoch number

        Returns:
            Dict with combined train/val metrics and learning rate
        """
        self.current_epoch = epoch

        # Train
        train_metrics = self.train_epoch()

        # Validate
        val_metrics = self.validate()

        # Combine metrics with learning rate
        metrics = {
            **train_metrics,
            **val_metrics,
            "learning_rate": self.scheduler.get_last_lr()[0],
            "epoch": epoch,
        }

        # Record in history
        self.history.append(metrics)

        return metrics

    def get_history_df(self):
        """Get training history as pandas DataFrame."""
        import pandas as pd
        return pd.DataFrame(self.history)

    def save_checkpoint(self, filename: str, is_best: bool = False) -> None:
        """Save training checkpoint.

        Args:
            filename: Checkpoint filename
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "backbone_state_dict": self.model.backbone.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "patience_counter": self.patience_counter,
        }

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        self.patience_counter = checkpoint.get("patience_counter", 0)

        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        print(f"Resumed from epoch {self.current_epoch}")

    def train(
        self,
        num_epochs: int,
        save_interval: int = 5,
        early_stopping_patience: Optional[int] = None,
    ) -> None:
        """Run full training loop.

        Args:
            num_epochs: Number of epochs to train
            save_interval: Save checkpoint every N epochs
            early_stopping_patience: Stop if val_loss doesn't improve for N epochs (None=disabled)
        """
        print(f"Starting training for {num_epochs} epochs")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        if early_stopping_patience:
            print(f"Early stopping: patience={early_stopping_patience} epochs")
        print(f"Device: {self.device}, Mixed precision: {self.mixed_precision}")
        print("-" * 50)

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            print(f"Epoch {epoch}: train_loss={train_metrics['train_loss']:.4f}")

            # Validate
            val_metrics = self.validate()
            if val_metrics:
                print(f"  val_loss={val_metrics['val_loss']:.4f}, "
                      f"trans_err={val_metrics['val_trans_error']:.4f}m, "
                      f"rot_err={val_metrics['val_rot_error']:.4f}rad")

                # Track best model
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    self.patience_counter = 0
                    self.save_checkpoint("best_model.pt", is_best=True)
                    print("  New best model saved!")
                else:
                    self.patience_counter += 1
                    if early_stopping_patience:
                        print(f"  No improvement ({self.patience_counter}/{early_stopping_patience})")

                # Early stopping check
                if early_stopping_patience and self.patience_counter >= early_stopping_patience:
                    print(f"\nEarly stopping triggered at epoch {epoch}")
                    break

            # Periodic checkpoint
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")

        # Save final model
        self.save_checkpoint("final_model.pt")
        print("Training complete!")


def train_perception(config: dict) -> PerceptionTrainer:
    """Train perception model from config.

    Args:
        config: Configuration dictionary

    Returns:
        Trained PerceptionTrainer instance
    """
    # Setup device
    device = config["hardware"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    # Check if undistortion is enabled
    undistort_enabled = config.get("calibration", {}).get("undistort", False)
    undistort_alpha = config.get("calibration", {}).get("alpha", 0.0)
    undistort_transform: Optional[UndistortTransform] = None

    # Load datasets (will load calibration if undistort is enabled)
    data_root = Path(config["data"]["root"]).expanduser()
    datasets = []

    # Load EuRoC sequences first to get calibration
    euroc_root = data_root / "euroc"
    euroc_dataset = None
    if euroc_root.exists() and config["data"]["euroc_sequences"]:
        try:
            euroc_dataset = EuRoCDataset(
                root=euroc_root,
                sequences=config["data"]["euroc_sequences"],
                transform=None,  # Will set later after undistort is configured
                sync_tolerance_ms=config["sync"]["tolerance_ms"],
                load_calibration=undistort_enabled,
            )
            datasets.append(euroc_dataset)
            print(f"Loaded EuRoC: {len(euroc_dataset)} samples")
        except Exception as e:
            print(f"Warning: Could not load EuRoC dataset: {e}")

    # Helper to create transforms with optional undistortion
    def make_transforms(calibration=None):
        undistort = None
        if undistort_enabled and calibration is not None:
            undistort = UndistortTransform.from_calibration(calibration, alpha=undistort_alpha)
        train_tf = get_train_transforms(
            image_size=config["model"]["image_size"],
            color_jitter=config["phase1"]["augmentation"]["color_jitter"],
            random_crop=config["phase1"]["augmentation"]["random_crop"],
            undistort_transform=undistort,
        )
        return train_tf

    # Set EuRoC transforms (with its own calibration)
    if euroc_dataset is not None:
        euroc_dataset.transform = make_transforms(euroc_dataset.calibration)
        if undistort_enabled and euroc_dataset.calibration is not None:
            print(f"EuRoC undistortion enabled (radtan, alpha={undistort_alpha})")

    # Load UZH-FPV sequences (with calibration for undistortion)
    # Empty list or None means auto-discover all sequences
    uzh_root = data_root / "uzh_fpv"
    uzh_sequences = config["data"].get("uzh_fpv_sequences", None)
    uzh_subsample = config["data"].get("uzh_fpv_subsample", 1)
    if uzh_root.exists():
        try:
            uzh_dataset = UZHFPVDataset(
                root=uzh_root,
                sequences=uzh_sequences if uzh_sequences else None,  # None = auto-discover
                transform=None,  # Will set after loading
                sync_tolerance_ms=config["sync"]["tolerance_ms"],
                subsample_rate=uzh_subsample,
                load_calibration=undistort_enabled,
            )
            uzh_dataset.transform = make_transforms(uzh_dataset.calibration)
            datasets.append(uzh_dataset)
            print(f"Loaded UZH-FPV: {len(uzh_dataset)} samples (subsample={uzh_subsample})")
            if undistort_enabled and uzh_dataset.calibration is not None:
                dist_model = getattr(uzh_dataset.calibration, "distortion_model", "radtan")
                print(f"UZH-FPV undistortion enabled ({dist_model}, alpha={undistort_alpha})")
        except Exception as e:
            print(f"Warning: Could not load UZH-FPV dataset: {e}")

    # Load TII-Racing dataset (with gate labels)
    tii_enabled = config["data"].get("tii_racing_enabled", False)
    tii_root = data_root / "tii_racing"
    if tii_enabled and tii_root.exists():
        try:
            tii_subsample = config["data"].get("tii_racing_subsample", 1)
            tii_dataset = TIIRacingDataset(
                root=tii_root,
                sequences=None,  # Auto-discover all flights
                transform=get_train_transforms(
                    image_size=config["model"]["image_size"],
                    color_jitter=config["phase1"]["augmentation"]["color_jitter"],
                    random_crop=config["phase1"]["augmentation"]["random_crop"],
                ),
                subsample_rate=tii_subsample,
                load_gate_labels=True,
            )
            datasets.append(tii_dataset)
            seq_info = tii_dataset.get_sequence_info()
            total_labeled = sum(s["n_labeled"] for s in seq_info.values())
            print(f"Loaded TII-Racing: {len(tii_dataset)} samples, {total_labeled} with gate labels")
        except Exception as e:
            print(f"Warning: Could not load TII-Racing dataset: {e}")

    if not datasets:
        raise RuntimeError("No datasets loaded! Check data paths in config.")

    # Combine datasets
    if len(datasets) > 1:
        from torch.utils.data import ConcatDataset
        full_dataset = ConcatDataset(datasets)
    else:
        full_dataset = datasets[0]

    # Split into train/val
    val_size = int(0.1 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["phase1"]["batch_size"],
        shuffle=True,
        num_workers=config["hardware"]["num_workers"],
        pin_memory=config["hardware"]["pin_memory"],
        collate_fn=collate_drone_samples,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["phase1"]["batch_size"],
        shuffle=False,
        num_workers=config["hardware"]["num_workers"],
        pin_memory=config["hardware"]["pin_memory"],
        collate_fn=collate_drone_samples,
    )

    # Create model (with optional gate head for multi-task learning)
    enable_gate_head = config["model"].get("enable_gate_head", False)
    model = PerceptionModel(
        arch=config["model"]["backbone"],
        pretrained=config["model"]["pretrained"],
        enable_gate_head=enable_gate_head,
    )
    if enable_gate_head:
        print("Multi-task learning enabled: pose + gate centroid")

    # Create trainer
    gate_loss_weight = config["phase1"].get("gate_loss_weight", 0.5)
    trainer = PerceptionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config["phase1"]["learning_rate"],
        weight_decay=config["phase1"]["weight_decay"],
        warmup_epochs=config["phase1"]["warmup_epochs"],
        total_epochs=config["phase1"]["epochs"],
        device=device,
        mixed_precision=config["hardware"]["mixed_precision"],
        checkpoint_dir=config["checkpoint"]["dir"],
        log_interval=config["phase1"]["log_interval"],
        gate_loss_weight=gate_loss_weight,
    )

    # Resume if specified
    if config["checkpoint"]["resume"]:
        trainer.load_checkpoint(config["checkpoint"]["resume"])

    # Train
    trainer.train(
        num_epochs=config["phase1"]["epochs"],
        save_interval=config["phase1"]["save_interval"],
        early_stopping_patience=config["phase1"].get("early_stopping_patience"),
    )

    return trainer
