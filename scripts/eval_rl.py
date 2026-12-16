#!/usr/bin/env python3
"""Evaluation script for trained RL drone racing agents.

Runs deterministic inference with torch.compile + BF16 autocast,
collecting metrics on reward, episode length, success rate, and gates passed.

Prerequisites:
    1. Trained RL checkpoint (from train_rl.py)
    2. DCL running via Steam/Proton

Usage:
    python scripts/eval_rl.py --checkpoint checkpoints/rl_checkpoints/ppo_drone_500000_steps.zip
    python scripts/eval_rl.py --checkpoint ... --episodes 50 --output results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("mss").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained RL agent for DCL drone racing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained RL model checkpoint (.zip)",
    )
    parser.add_argument(
        "--perception-checkpoint",
        type=str,
        default="checkpoints/best_model_v2.pt",
        help="Path to Phase 1 perception model checkpoint",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile optimization",
    )
    parser.add_argument(
        "--benchmark-latency",
        action="store_true",
        help="Benchmark inference latency with CUDA events",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


def benchmark_latency(model, env, num_steps: int = 1000) -> dict:
    """Benchmark inference latency using CUDA events.

    Args:
        model: Trained SB3 model
        env: Gym environment
        num_steps: Number of steps to benchmark

    Returns:
        Dict with latency statistics
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Benchmarking latency over {num_steps} steps...")

    latencies = []
    obs, _ = env.reset()

    for _ in range(num_steps):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            action, _ = model.predict(obs, deterministic=True)
        end_event.record()

        torch.cuda.synchronize()
        latencies.append(start_event.elapsed_time(end_event))

        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()

    latencies = np.array(latencies)
    return {
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
    }


def evaluate(
    model,
    env,
    num_episodes: int,
    device: str = "cuda",
    verbose: bool = False,
) -> dict:
    """Run evaluation episodes with deterministic policy.

    Args:
        model: Trained SB3 model
        env: Gym environment
        num_episodes: Number of episodes to run
        device: Device for inference
        verbose: Print per-episode results

    Returns:
        Dict with aggregated metrics
    """
    logger = logging.getLogger(__name__)

    episode_rewards = []
    episode_lengths = []
    gates_passed = []
    successes = []
    mean_velocities = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        ep_gates = 0
        episode_velocities = []

        while not done:
            if device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    action, _ = model.predict(obs, deterministic=True)
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += reward
            steps += 1

            # Track velocity magnitude (obs[16:19] = vx, vy, vz)
            velocity_mag = np.linalg.norm(obs[16:19])
            episode_velocities.append(velocity_mag)

            # Track gates if available in info
            if "gates_passed" in info:
                ep_gates = info["gates_passed"]

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        gates_passed.append(ep_gates)
        mean_velocities.append(np.mean(episode_velocities) if episode_velocities else 0.0)

        # Consider success if we passed at least one gate and didn't crash early
        success = ep_gates > 0 and steps > 50
        successes.append(success)

        if verbose:
            logger.info(
                f"Episode {ep + 1}/{num_episodes}: "
                f"reward={total_reward:.2f}, "
                f"length={steps}, "
                f"gates={ep_gates}, "
                f"success={success}"
            )

    return {
        "num_episodes": num_episodes,
        "reward_mean": float(np.mean(episode_rewards)),
        "reward_std": float(np.std(episode_rewards)),
        "reward_min": float(np.min(episode_rewards)),
        "reward_max": float(np.max(episode_rewards)),
        "length_mean": float(np.mean(episode_lengths)),
        "length_std": float(np.std(episode_lengths)),
        "gates_mean": float(np.mean(gates_passed)),
        "gates_max": int(np.max(gates_passed)),
        "velocity_mean": float(np.mean(mean_velocities)),
        "velocity_std": float(np.std(mean_velocities)),
        "success_rate": float(np.mean(successes)),
    }


def main() -> int:
    """Main evaluation entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("DCL Drone Racing - RL Evaluation")
    logger.info("=" * 60)

    # Check checkpoint exists
    if not Path(args.checkpoint).exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        return 1

    if not Path(args.perception_checkpoint).exists():
        logger.error(f"Perception checkpoint not found: {args.perception_checkpoint}")
        return 1

    # Import dependencies
    try:
        from rl_drones.rl.custom_policy import load_ppo_checkpoint
    except ImportError:
        logger.error("stable-baselines3 not installed. Run: pip install stable-baselines3")
        return 1

    from rl_drones.rl.env import DroneRacingEnv

    # Create environment
    logger.info("Creating environment...")
    logger.info(f"  Perception checkpoint: {args.perception_checkpoint}")
    logger.info(f"  Device: {args.device}")

    env = DroneRacingEnv(
        checkpoint_path=args.perception_checkpoint,
        device=args.device,
        use_compile=not args.no_compile,
        use_v2=True,
    )

    # Load model
    logger.info(f"Loading model from: {args.checkpoint}")
    model = load_ppo_checkpoint(args.checkpoint, env=env, device=args.device)

    # Apply torch.compile to policy if enabled
    if not args.no_compile and args.device == "cuda":
        logger.info("Applying torch.compile to policy (mode=reduce-overhead)...")
        try:
            model.policy = torch.compile(model.policy, mode="reduce-overhead")
            logger.info("  torch.compile applied successfully")
        except Exception as e:
            logger.warning(f"  torch.compile failed: {e}")

    # Run evaluation
    logger.info("=" * 60)
    logger.info(f"Running {args.episodes} evaluation episodes...")
    logger.info("Ensure DCL is running via Steam!")
    logger.info("=" * 60)

    results = {"checkpoint": args.checkpoint}

    try:
        eval_results = evaluate(
            model=model,
            env=env,
            num_episodes=args.episodes,
            device=args.device,
            verbose=args.verbose,
        )
        results["evaluation"] = eval_results

        logger.info("=" * 60)
        logger.info("Evaluation Results:")
        logger.info(f"  Episodes: {eval_results['num_episodes']}")
        logger.info(f"  Reward: {eval_results['reward_mean']:.2f} ± {eval_results['reward_std']:.2f}")
        logger.info(f"  Length: {eval_results['length_mean']:.1f} ± {eval_results['length_std']:.1f}")
        logger.info(f"  Gates: {eval_results['gates_mean']:.2f} (max: {eval_results['gates_max']})")
        logger.info(f"  Velocity: {eval_results['velocity_mean']:.2f} ± {eval_results['velocity_std']:.2f} m/s")
        logger.info(f"  Success rate: {eval_results['success_rate'] * 100:.1f}%")

        # Benchmark latency if requested
        if args.benchmark_latency and args.device == "cuda":
            latency_results = benchmark_latency(model, env)
            results["latency"] = latency_results

            logger.info("=" * 60)
            logger.info("Latency Benchmark:")
            logger.info(f"  Mean: {latency_results['mean_ms']:.2f} ms")
            logger.info(f"  P50: {latency_results['p50_ms']:.2f} ms")
            logger.info(f"  P95: {latency_results['p95_ms']:.2f} ms")
            logger.info(f"  P99: {latency_results['p99_ms']:.2f} ms")

        # Save results if output specified
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to: {output_path}")

    except KeyboardInterrupt:
        logger.info("Evaluation interrupted by user")

    finally:
        env.close()

    logger.info("Evaluation complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
