#!/usr/bin/env python3
"""Training script for RLGym 2.0 drone racing.

Trains a PPO agent to fly through gates in DCL (Drone Champions League)
using the frozen Phase 1 perception model for observations.

Prerequisites:
    1. Phase 1 training complete: checkpoints/best_model.pt exists
    2. DCL running via Steam/Proton
    3. User in 'uinput' group for virtual gamepad
    4. wmctrl and xdotool installed

Usage:
    python scripts/train_rl.py
    python scripts/train_rl.py --timesteps 500000 --checkpoint checkpoints/custom.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3.common.callbacks import BaseCallback


class TimeTrackingCallback(BaseCallback):
    """Track cumulative wall-clock training time across pause/resume."""

    def __init__(self, save_path: str, save_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = Path(save_path)
        self.save_freq = save_freq
        self.metadata_file = self.save_path / "training_metadata.json"
        self._start_time = 0.0
        self._prior_elapsed = 0.0
        self._last_save = 0

    def _init_callback(self) -> bool:
        self.save_path.mkdir(parents=True, exist_ok=True)
        self._start_time = time.time()

        if self.metadata_file.exists():
            with open(self.metadata_file) as f:
                data = json.load(f)
                self._prior_elapsed = data.get("elapsed_time_seconds", 0.0)
                if self.verbose:
                    print(f"Resuming with {self._prior_elapsed/3600:.2f}h prior training")
        return True

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_save >= self.save_freq:
            self._save_metadata()
            self._last_save = self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self._save_metadata()

    def _save_metadata(self) -> None:
        total = self._prior_elapsed + (time.time() - self._start_time)
        with open(self.metadata_file, "w") as f:
            json.dump({
                "elapsed_time_seconds": total,
                "elapsed_time_hours": total / 3600,
                "num_timesteps": self.num_timesteps,
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, indent=2)


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Reduce noise from external libraries
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("mss").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train PPO agent for DCL drone racing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Training parameters
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1_000_000,
        help="Total training timesteps",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pt",
        help="Path to Phase 1 perception model checkpoint",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/ppo_drone_racing",
        help="Path to save trained RL model",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference and training",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile optimization",
    )

    # PPO hyperparameters
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="Steps per rollout buffer update",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Minibatch size",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=10,
        help="Number of epochs per update",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda",
    )
    parser.add_argument(
        "--clip-range",
        type=float,
        default=0.2,
        help="PPO clip range",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.01,
        help="Entropy coefficient",
    )

    # Environment parameters
    parser.add_argument(
        "--gate-reward",
        type=float,
        default=10.0,
        help="Reward for passing a gate",
    )
    parser.add_argument(
        "--crash-penalty",
        type=float,
        default=-100.0,
        help="Penalty for crashing",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Seconds before timeout termination",
    )
    parser.add_argument(
        "--reset-cooldown",
        type=float,
        default=2.0,
        help="Seconds to wait after reset",
    )

    # Logging
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log every N updates",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=50000,
        help="Save checkpoint every N timesteps",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    # Resume training
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to existing RL model to resume training",
    )

    return parser.parse_args()


def check_prerequisites(checkpoint_path: str) -> bool:
    """Check that all prerequisites are met.

    Args:
        checkpoint_path: Path to Phase 1 checkpoint.

    Returns:
        True if all checks pass.
    """
    logger = logging.getLogger(__name__)
    all_ok = True

    # Check Phase 1 checkpoint
    if not Path(checkpoint_path).exists():
        logger.error(
            f"Phase 1 checkpoint not found: {checkpoint_path}\n"
            "Train Phase 1 first: python -m scripts.train_perception"
        )
        all_ok = False

    # Check uinput access
    import os
    if not os.path.exists("/dev/uinput"):
        logger.error(
            "/dev/uinput not found. Load uinput module: sudo modprobe uinput"
        )
        all_ok = False
    elif not os.access("/dev/uinput", os.W_OK):
        logger.error(
            "/dev/uinput not writable. Add user to 'uinput' group.\n"
            "See: drone_racing/rl/actions.py for setup instructions."
        )
        all_ok = False

    # Check wmctrl
    import shutil
    if shutil.which("wmctrl") is None:
        logger.warning(
            "wmctrl not found. Install: sudo apt install wmctrl\n"
            "Window detection may not work without it."
        )

    return all_ok


def main() -> int:
    """Main training entry point.

    Returns:
        Exit code (0 for success).
    """
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("DCL Drone Racing - RLGym 2.0 Training")
    logger.info("=" * 60)

    # Check prerequisites
    if not check_prerequisites(args.checkpoint):
        return 1

    # Import here to avoid slow imports if checks fail
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    except ImportError:
        logger.error(
            "stable-baselines3 not installed. Run:\n"
            "pip install stable-baselines3"
        )
        return 1

    from drone_racing.rl.env import DroneRacingEnv

    # Create environment
    logger.info("Creating environment...")
    logger.info(f"  Perception checkpoint: {args.checkpoint}")
    logger.info(f"  Device: {args.device}")

    env = DroneRacingEnv(
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_compile=not args.no_compile,
        gate_reward=args.gate_reward,
        crash_penalty=args.crash_penalty,
        timeout_seconds=args.timeout,
        reset_cooldown=args.reset_cooldown,
    )

    # Create or load model
    if args.resume:
        logger.info(f"Resuming from: {args.resume}")
        model = PPO.load(args.resume, env=env, device=args.device)
    else:
        logger.info("Creating new PPO model...")
        logger.info(f"  Learning rate: {args.learning_rate}")
        logger.info(f"  Steps per update: {args.n_steps}")
        logger.info(f"  Batch size: {args.batch_size}")
        logger.info(f"  Epochs: {args.n_epochs}")
        logger.info(f"  Gamma: {args.gamma}")
        logger.info(f"  GAE lambda: {args.gae_lambda}")
        logger.info(f"  Clip range: {args.clip_range}")
        logger.info(f"  Entropy coef: {args.ent_coef}")

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            verbose=1,
            device=args.device,
            tensorboard_log="logs/rl_tensorboard",
        )

    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_interval,
        save_path="checkpoints/rl_checkpoints",
        name_prefix="ppo_drone",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    time_callback = TimeTrackingCallback(
        save_path="checkpoints/rl_checkpoints",
        save_freq=args.save_interval,
        verbose=1,
    )

    callbacks = CallbackList([checkpoint_callback, time_callback])

    # Ensure checkpoint directory exists
    Path("checkpoints/rl_checkpoints").mkdir(parents=True, exist_ok=True)
    Path("logs/rl_tensorboard").mkdir(parents=True, exist_ok=True)

    # Start training
    logger.info("=" * 60)
    logger.info(f"Starting training for {args.timesteps:,} timesteps...")
    logger.info("Ensure DCL is running via Steam!")
    logger.info("=" * 60)

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=args.log_interval,
            progress_bar=True,
        )

        # Save final model
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
        logger.info(f"Model saved to: {save_path}")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        # Save interrupted model
        interrupt_path = Path(args.save_path).with_suffix(".interrupted.zip")
        model.save(interrupt_path)
        logger.info(f"Interrupted model saved to: {interrupt_path}")

    finally:
        env.close()

    logger.info("Training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
