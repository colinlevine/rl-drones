#!/usr/bin/env python3
"""Evaluate behavioral cloning policy in DCL environment.

Runs the trained BC policy in the DCL simulator to measure performance
before RL fine-tuning.

Usage:
    python scripts/eval_bc.py
    python scripts/eval_bc.py --episodes 20 -v
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# Configuration (edit these as needed)
# =============================================================================
PERCEPTION_CHECKPOINT = "checkpoints/best_model_v2.pt"
BC_CHECKPOINT = "checkpoints/bc_policy.pt"
NUM_EPISODES = 10
# =============================================================================


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Reduce noise
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("mss").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate BC policy in DCL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--perception-checkpoint",
        type=str,
        default=PERCEPTION_CHECKPOINT,
        help="Path to perception model checkpoint",
    )
    parser.add_argument(
        "--bc-checkpoint",
        type=str,
        default=BC_CHECKPOINT,
        help="Path to BC policy checkpoint",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=NUM_EPISODES,
        help="Number of episodes to run",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile optimization",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


def main() -> int:
    """Main evaluation function.

    Returns:
        Exit code (0 for success)
    """
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("Behavioral Cloning Evaluation")
    logger.info("=" * 60)

    # Check prerequisites
    if not Path(args.perception_checkpoint).exists():
        logger.error(f"Perception checkpoint not found: {args.perception_checkpoint}")
        return 1

    if not Path(args.bc_checkpoint).exists():
        logger.error(f"BC checkpoint not found: {args.bc_checkpoint}")
        logger.error("Train BC first via notebooks/04_behavioral_cloning.ipynb")
        return 1

    # Import components
    from drone_racing.rl.bc_policy import BCPolicy
    from drone_racing.rl.env import DroneRacingEnv

    # Load BC policy
    logger.info(f"Loading BC policy from {args.bc_checkpoint}...")
    checkpoint = torch.load(args.bc_checkpoint, map_location=args.device)

    policy = BCPolicy(obs_dim=150, action_dim=4)
    if "model_state_dict" in checkpoint:
        policy.load_state_dict(checkpoint["model_state_dict"])
    else:
        policy.load_state_dict(checkpoint)

    policy.to(args.device)
    policy.eval()

    # Compile for inference
    if not args.no_compile and hasattr(torch, "compile"):
        try:
            policy = torch.compile(policy, mode="reduce-overhead")
            logger.info("Policy compiled with torch.compile")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}")

    # Create environment
    logger.info("Creating DCL environment...")
    logger.info(f"  Perception checkpoint: {args.perception_checkpoint}")
    logger.info(f"  Device: {args.device}")

    env = DroneRacingEnv(
        checkpoint_path=args.perception_checkpoint,
        device=args.device,
        use_compile=not args.no_compile,
        use_v2=True,  # Use V2 observations (150D)
    )

    # Run evaluation episodes
    logger.info("=" * 60)
    logger.info(f"Running {args.episodes} evaluation episodes...")
    logger.info("Ensure DCL is running in Freestyle + Acro mode!")
    logger.info("=" * 60)

    episode_rewards = []
    episode_lengths = []
    episode_gates = []
    episode_mean_velocities = []

    try:
        for episode in range(1, args.episodes + 1):
            obs, info = env.reset()
            done = False
            episode_reward = 0.0
            episode_length = 0
            gates_passed = 0
            episode_velocities = []

            while not done:
                # Get action from BC policy
                with torch.no_grad():
                    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=args.device)
                    obs_tensor = obs_tensor.unsqueeze(0)  # Add batch dim

                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        action = policy(obs_tensor)

                    action = action.squeeze(0).float().cpu().numpy()

                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                episode_reward += reward
                episode_length += 1

                # Track velocity magnitude (obs[16:19] = vx, vy, vz)
                velocity_mag = np.linalg.norm(obs[16:19])
                episode_velocities.append(velocity_mag)

                if info.get("gate_passed", False):
                    gates_passed += 1

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_gates.append(gates_passed)
            episode_mean_velocities.append(np.mean(episode_velocities) if episode_velocities else 0.0)

            logger.info(
                f"Episode {episode:3d} | "
                f"Reward: {episode_reward:8.2f} | "
                f"Length: {episode_length:4d} | "
                f"Gates: {gates_passed}"
            )

    except KeyboardInterrupt:
        logger.info("Evaluation interrupted by user")

    finally:
        env.close()

    # Print summary
    if episode_rewards:
        logger.info("=" * 60)
        logger.info("Evaluation Summary")
        logger.info("=" * 60)
        logger.info(f"Episodes completed: {len(episode_rewards)}")
        logger.info(
            f"Reward: {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f} "
            f"(min: {np.min(episode_rewards):.2f}, max: {np.max(episode_rewards):.2f})"
        )
        logger.info(
            f"Episode length: {np.mean(episode_lengths):.1f} +/- {np.std(episode_lengths):.1f}"
        )
        logger.info(
            f"Gates passed: {np.mean(episode_gates):.2f} +/- {np.std(episode_gates):.2f} "
            f"(total: {sum(episode_gates)})"
        )
        logger.info(
            f"Mean velocity: {np.mean(episode_mean_velocities):.2f} +/- {np.std(episode_mean_velocities):.2f} m/s"
        )
        logger.info(
            f"Success rate: {100 * sum(1 for g in episode_gates if g > 0) / len(episode_gates):.1f}%"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
