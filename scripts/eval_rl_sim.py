#!/usr/bin/env python3
"""Evaluate RL policy in the physics simulator.

Usage:
    python scripts/eval_rl_sim.py
    python scripts/eval_rl_sim.py --checkpoint checkpoints/sim_rl/ppo_sim_best
    python scripts/eval_rl_sim.py --episodes 50 --render
    python scripts/eval_rl_sim.py --track random --domain-rand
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

RL_CHECKPOINT = "checkpoints/sim_rl/multi_track/final/ppo_sim_best"


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RL policy in physics simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=RL_CHECKPOINT,
        help="Path to RL policy checkpoint (.zip or without extension)",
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
        default="drl",
        choices=["circle", "oval", "figure8", "split_s", "random", "straight", "drl"],
        help="Track type",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        help="Enable domain randomization",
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
    logger.info("RL Policy Evaluation (Physics Simulator)")
    logger.info("=" * 60)

    # Load RL policy
    try:
        from rl_drones.rl.custom_policy import load_ppo_checkpoint
    except ImportError:
        logger.error("stable-baselines3 not installed. Run: pip install stable-baselines3")
        return 1

    logger.info(f"Loading RL policy: {args.checkpoint}")
    model = load_ppo_checkpoint(args.checkpoint, device=args.device)

    # Create environment (GPU-batched, single env for eval)
    from rl_drones.sim import DroneRacingSimEnv

    env = DroneRacingSimEnv(
        num_envs=1,
        track=args.track,
        domain_rand=args.domain_rand,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
    )

    # Enable monitor rendering if requested
    if args.render:
        import cv2
        env.enable_monitor_env(env_idx=0)
        logger.info("Monitor rendering enabled")

    logger.info(f"Track: {args.track}, Domain rand: {args.domain_rand}")

    # Evaluate
    episode_stats = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        # GPU env returns batched obs, squeeze for single env
        if isinstance(obs, np.ndarray) and obs.ndim > 1:
            obs = obs[0]
        episode_reward = 0.0
        episode_steps = 0
        gates_passed = 0

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)

            # GPU env expects batched actions
            if action.ndim == 1:
                action = action[np.newaxis, :]

            obs, reward, terminated, truncated, info = env.step(action)

            # Unbatch results
            if isinstance(obs, np.ndarray) and obs.ndim > 1:
                obs = obs[0]
            reward = float(reward[0]) if hasattr(reward, '__getitem__') else float(reward)
            terminated = bool(terminated[0]) if hasattr(terminated, '__getitem__') else bool(terminated)
            truncated = bool(truncated[0]) if hasattr(truncated, '__getitem__') else bool(truncated)
            if isinstance(info, list):
                info = info[0]

            episode_reward += reward
            episode_steps += 1
            done = terminated or truncated

            if done and "_final_gates_passed" in info and len(info["_final_gates_passed"]) > 0:
                gates_passed = int(info["_final_gates_passed"][0])
            elif "gates_passed" in info:
                gp = info["gates_passed"]
                gates_passed = int(gp[0]) if hasattr(gp, "__getitem__") else int(gp)

            if done and "_final_episode_rewards" in info and len(info["_final_episode_rewards"]) > 0:
                episode_reward = float(info["_final_episode_rewards"][0])

            if args.render:
                frame = env.render_monitor()
                if frame is not None:
                    cv2.imshow("Eval Monitor", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(1)

        default_term = "truncated" if truncated else "terminated"
        term_reason = info.get("episode", {}).get("termination_reason") or default_term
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
    if args.render:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
