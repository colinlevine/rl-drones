#!/usr/bin/env python3
"""Evaluate behavioral cloning policy in the physics simulator.

Usage:
    python scripts/eval_bc_sim.py
    python scripts/eval_bc_sim.py --episodes 50 --render
    python scripts/eval_bc_sim.py --track random --domain-rand
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BC_CHECKPOINT = "checkpoints/bc_policy.pt"


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate BC policy in physics simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=BC_CHECKPOINT,
        help="Path to BC policy checkpoint",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of episodes",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="Max steps per episode",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="oval",
        choices=["oval", "figure8", "split_s", "random", "straight"],
        help="Track type",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        help="Enable domain randomization",
    )
    parser.add_argument(
        "--curriculum-stage",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Curriculum stage",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable 3D visualization",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose logging",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("BC Policy Evaluation (Physics Simulator)")
    logger.info("=" * 60)

    # Load BC policy
    from drone_racing.rl import load_bc_policy

    logger.info(f"Loading BC policy: {args.checkpoint}")
    policy = load_bc_policy(args.checkpoint, device=args.device, use_compile=True)
    policy.eval()

    # Create environment
    from drone_racing.sim import DroneRacingSimEnv

    env = DroneRacingSimEnv(
        render_mode="human" if args.render else None,
        track=args.track,
        domain_rand=args.domain_rand,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    env.set_curriculum_stage(args.curriculum_stage)

    logger.info(f"Track: {args.track}, Domain rand: {args.domain_rand}")
    logger.info(f"Curriculum stage: {args.curriculum_stage}")

    # Evaluate
    episode_stats = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        gates_passed = 0

        done = False
        while not done:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(args.device)
                action = policy(obs_t).cpu().numpy().squeeze()

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_steps += 1
            gates_passed = info.get("gates_passed", gates_passed)

            if args.render:
                env.render()

            done = terminated or truncated

        term_reason = info.get("episode", {}).get("termination_reason", "unknown")
        episode_stats.append({
            "reward": episode_reward,
            "steps": episode_steps,
            "gates": gates_passed,
            "term": term_reason,
        })

        logger.info(
            f"Ep {ep+1}/{args.episodes}: reward={episode_reward:.1f}, "
            f"steps={episode_steps}, gates={gates_passed}, term={term_reason}"
        )

    # Summary
    rewards = [s["reward"] for s in episode_stats]
    gates = [s["gates"] for s in episode_stats]

    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info(f"Reward: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    logger.info(f"Gates:  {np.mean(gates):.1f} ± {np.std(gates):.1f} (total={sum(gates)})")
    logger.info(f"Success rate (≥1 gate): {100*sum(1 for g in gates if g > 0)/len(gates):.0f}%")
    logger.info("=" * 60)

    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
