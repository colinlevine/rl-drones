#!/usr/bin/env python3
"""Entry point for Phase 1 perception pretraining.

Usage:
    python scripts/train_perception.py --config configs/default.yaml
    python scripts/train_perception.py --config configs/default.yaml --epochs 100
"""

import argparse
from pathlib import Path

import yaml
import torch

from drone_racing.training.phase1_perception import train_perception


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train perception backbone for drone racing"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        choices=["resnet18", "mobilenetv3_large"],
        default=None,
        help="Override backbone architecture",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override data root directory",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Override checkpoint directory",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision",
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Override config with command line arguments
    if args.epochs is not None:
        config["phase1"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["phase1"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["phase1"]["learning_rate"] = args.lr
    if args.backbone is not None:
        config["model"]["backbone"] = args.backbone
    if args.data_root is not None:
        config["data"]["root"] = args.data_root
    if args.checkpoint_dir is not None:
        config["checkpoint"]["dir"] = args.checkpoint_dir
    if args.resume is not None:
        config["checkpoint"]["resume"] = args.resume
    if args.no_cuda:
        config["hardware"]["device"] = "cpu"
    if args.no_amp:
        config["hardware"]["mixed_precision"] = False

    # Print configuration
    print("=" * 60)
    print("Phase 1: Perception Pretraining")
    print("=" * 60)
    print(f"Backbone: {config['model']['backbone']}")
    print(f"Image size: {config['model']['image_size']}")
    print(f"Batch size: {config['phase1']['batch_size']}")
    print(f"Learning rate: {config['phase1']['learning_rate']}")
    print(f"Epochs: {config['phase1']['epochs']}")
    print(f"Device: {config['hardware']['device']}")
    print(f"Mixed precision: {config['hardware']['mixed_precision']}")
    print(f"Data root: {config['data']['root']}")
    print("=" * 60)

    # Check CUDA
    if config["hardware"]["device"] == "cuda":
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
            print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("Warning: CUDA requested but not available, using CPU")
            config["hardware"]["device"] = "cpu"

    # Train
    trainer = train_perception(config)

    print("\nTraining complete!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"Checkpoints saved to: {config['checkpoint']['dir']}")


if __name__ == "__main__":
    main()
