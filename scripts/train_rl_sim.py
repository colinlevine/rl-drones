#!/usr/bin/env python3
"""Training script for MonoRace-style drone racing simulator.

Trains a PPO agent in the high-throughput physics-based simulator.
No external dependencies (DCL, gamepad, etc.) required.

Features:
    - 25,000+ environment steps/second with vectorized envs
    - Domain randomization for sim-to-real transfer
    - BC warm-start from behavioral cloning policy
    - Curriculum learning with automatic stage advancement
    - Same 150D observation space as real perception pipeline

Usage:
    python scripts/train_rl_sim.py
    python scripts/train_rl_sim.py --timesteps 10000000 --n-envs 16
    python scripts/train_rl_sim.py --track random --domain-rand
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# BC Warm-Start Configuration
# =============================================================================
BC_CHECKPOINT = "checkpoints/bc_policy.pt"
# =============================================================================


def load_bc_weights_into_ppo(model, bc_checkpoint: str, logger) -> bool:
    """Load BC policy weights into PPO actor.

    Maps BC mHC policy weights to the corresponding layers in mHCActorCriticPolicy.

    Args:
        model: SB3 PPO model with mHCActorCriticPolicy
        bc_checkpoint: Path to BC policy checkpoint
        logger: Logger instance

    Returns:
        True if weights were loaded, False otherwise
    """
    import torch

    bc_path = Path(bc_checkpoint)
    if not bc_path.exists():
        logger.warning(f"BC checkpoint not found: {bc_checkpoint}")
        logger.warning("Training from random initialization")
        return False

    try:
        checkpoint = torch.load(bc_checkpoint, map_location=model.device)

        if "model_state_dict" in checkpoint:
            bc_state = checkpoint["model_state_dict"]
        else:
            bc_state = checkpoint

        actor_state = model.policy.state_dict()

        # Map BC mhc.* keys to SB3 policy_net.* keys
        loaded_count = 0
        total_mapped = 0

        for bc_key, bc_tensor in bc_state.items():
            if bc_key.startswith("mhc."):
                sb3_key = "policy_net." + bc_key[4:]
                total_mapped += 1

                if sb3_key in actor_state:
                    if bc_tensor.shape == actor_state[sb3_key].shape:
                        actor_state[sb3_key] = bc_tensor
                        loaded_count += 1
                    else:
                        logger.warning(
                            f"Shape mismatch for {bc_key}: "
                            f"BC={bc_tensor.shape}, SB3={actor_state[sb3_key].shape}"
                        )
                else:
                    logger.debug(f"BC key {bc_key} -> {sb3_key} not found in SB3 policy")

        model.policy.load_state_dict(actor_state)
        logger.info(f"Loaded {loaded_count}/{total_mapped} BC mHC weights into PPO actor")
        return loaded_count > 0

    except Exception as e:
        logger.warning(f"Failed to load BC weights: {e}")
        logger.warning("Training from random initialization")
        return False


class SimTimeTrackingCallback:
    """Track cumulative wall-clock training time and throughput."""

    def __init__(self, save_path: str, save_freq: int = 10000, verbose: int = 0):
        from stable_baselines3.common.callbacks import BaseCallback
        self._base_class = BaseCallback

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback

        class _SimTimeTrackingCallback(BaseCallback):
            def __init__(self, save_path: str, save_freq: int = 10000, verbose: int = 0):
                super().__init__(verbose)
                self.save_path = Path(save_path)
                self.save_freq = save_freq
                self.metadata_file = self.save_path / "training_metadata.json"
                self._start_time = 0.0
                self._prior_elapsed = 0.0
                self._last_save = 0
                self._last_timesteps = 0
                self._last_throughput_time = 0.0

            def _init_callback(self) -> bool:
                self.save_path.mkdir(parents=True, exist_ok=True)
                self._start_time = time.time()
                self._last_throughput_time = self._start_time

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
                now = time.time()
                total = self._prior_elapsed + (now - self._start_time)

                # Compute throughput
                dt = now - self._last_throughput_time
                d_steps = self.num_timesteps - self._last_timesteps
                throughput = d_steps / dt if dt > 0 else 0

                self._last_throughput_time = now
                self._last_timesteps = self.num_timesteps

                # Log to tensorboard
                if self.logger is not None:
                    self.logger.record("time/steps_per_second", throughput)
                    self.logger.record("time/total_hours", total / 3600)

                with open(self.metadata_file, "w") as f:
                    json.dump({
                        "elapsed_time_seconds": total,
                        "elapsed_time_hours": total / 3600,
                        "num_timesteps": self.num_timesteps,
                        "throughput_steps_per_second": throughput,
                        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }, f, indent=2)

        return _SimTimeTrackingCallback(*args, **kwargs)


class SimCurriculumCallback:
    """Auto-advance curriculum stages based on success rate."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback

        class _SimCurriculumCallback(BaseCallback):
            def __init__(
                self,
                eval_freq: int = 10000,
                success_threshold: float = 0.8,
                save_on_advance: bool = True,
                verbose: int = 0,
            ):
                super().__init__(verbose)
                self.eval_freq = eval_freq
                self.success_threshold = success_threshold
                self.save_on_advance = save_on_advance

                self._episode_gates: list[int] = []
                self._episode_rewards: list[float] = []
                self._last_eval = 0
                self._current_stage = 1

            def _init_callback(self) -> bool:
                return True

            def _on_step(self) -> bool:
                # Track episode end info
                infos = self.locals.get("infos", [])
                for info in infos:
                    if "episode" in info:
                        ep_info = info["episode"]
                        self._episode_gates.append(ep_info.get("gates_passed", 0))
                        self._episode_rewards.append(ep_info.get("total_reward", 0))

                # Periodic evaluation
                if self.num_timesteps - self._last_eval >= self.eval_freq:
                    self._evaluate_and_advance()
                    self._last_eval = self.num_timesteps

                return True

            def _evaluate_and_advance(self) -> None:
                if len(self._episode_gates) < 10:
                    return

                # Calculate recent success rate (passed at least 1 gate)
                recent_gates = self._episode_gates[-100:]
                success_rate = sum(1 for g in recent_gates if g > 0) / len(recent_gates)
                avg_gates = np.mean(recent_gates)
                avg_reward = np.mean(self._episode_rewards[-100:]) if self._episode_rewards else 0

                # Log to TensorBoard
                if self.logger is not None:
                    self.logger.record("curriculum/stage", self._current_stage)
                    self.logger.record("curriculum/success_rate", success_rate)
                    self.logger.record("curriculum/avg_gates_passed", avg_gates)
                    self.logger.record("curriculum/avg_episode_reward", avg_reward)

                # Advance if threshold met
                if success_rate > self.success_threshold and self._current_stage < 4:
                    self._current_stage += 1

                    # Update all environments
                    for env in self.training_env.envs:
                        try:
                            env.unwrapped.set_curriculum_stage(self._current_stage)
                        except AttributeError:
                            pass

                    if self.verbose:
                        print(
                            f"Curriculum: stage {self._current_stage - 1} -> {self._current_stage} "
                            f"(success_rate={success_rate:.2f}, avg_gates={avg_gates:.1f})"
                        )

                    # Save checkpoint
                    if self.save_on_advance:
                        path = f"checkpoints/sim_rl/ppo_stage{self._current_stage}.zip"
                        Path(path).parent.mkdir(parents=True, exist_ok=True)
                        self.model.save(path)
                        if self.verbose:
                            print(f"Saved stage checkpoint: {path}")

                    # Clear history for new stage
                    self._episode_gates.clear()
                    self._episode_rewards.clear()

            def _on_training_end(self) -> None:
                pass

        return _SimCurriculumCallback(*args, **kwargs)


class RenderCallback:
    """Callback to render all environments in a grid during training."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback
        import cv2

        class _RenderCallback(BaseCallback):
            def __init__(self, render_freq: int = 1, verbose: int = 0):
                super().__init__(verbose)
                self.render_freq = render_freq
                self._window_created = False
                self._first_frame = True

            def _on_step(self) -> bool:
                if self.n_calls % self.render_freq == 0:
                    infos = self.locals.get("infos", [])
                    frames = []
                    for info in infos:
                        if "rgb_frame" in info and info["rgb_frame"] is not None:
                            frames.append(info["rgb_frame"])

                    if frames:
                        if self._first_frame:
                            print(f"Rendering {len(frames)} envs in grid...")
                            self._first_frame = False
                        grid = self._make_grid(frames)
                        cv2.imshow("Training (all envs)", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
                        cv2.waitKey(1)
                        self._window_created = True
                return True

            def _make_grid(self, frames: list) -> np.ndarray:
                """Arrange frames in 2-row grid."""
                import cv2
                n = len(frames)
                if n == 0:
                    return np.zeros((100, 100, 3), dtype=np.uint8)

                # Determine grid layout (2 rows)
                cols = (n + 1) // 2
                rows = 2 if n > 1 else 1

                # Resize frames to fit all on screen (40% of original)
                h, w = frames[0].shape[:2]
                target_h, target_w = h * 2 // 5, w * 2 // 5

                resized = []
                for f in frames:
                    resized.append(cv2.resize(f, (target_w, target_h)))

                # Pad with black if odd number
                while len(resized) < rows * cols:
                    resized.append(np.zeros((target_h, target_w, 3), dtype=np.uint8))

                # Build grid
                grid_rows = []
                for r in range(rows):
                    row_frames = resized[r * cols : (r + 1) * cols]
                    grid_rows.append(np.hstack(row_frames))

                return np.vstack(grid_rows)

            def _on_training_end(self) -> None:
                if self._window_created:
                    import cv2
                    cv2.destroyAllWindows()

        return _RenderCallback(*args, **kwargs)


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train PPO agent in drone racing simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Training parameters
    parser.add_argument(
        "--timesteps",
        type=int,
        default=10_000_000,
        help="Total training timesteps",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/sim_rl/ppo_sim",
        help="Path to save trained RL model",
    )

    # Environment parameters
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="snake",
        choices=["snake", "oval", "figure8", "split_s", "random", "straight"],
        help="Track type",
    )
    parser.add_argument(
        "--random-track-gates",
        type=int,
        default=5,
        help="Number of gates for random tracks",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        default=True,
        help="Enable domain randomization",
    )
    parser.add_argument(
        "--no-domain-rand",
        action="store_false",
        dest="domain_rand",
        help="Disable domain randomization",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=2000,
        help="Maximum steps per episode",
    )

    # Observation noise (sim-to-real)
    parser.add_argument(
        "--obs-noise-pose",
        type=float,
        default=0.05,
        help="Noise std for pose observation",
    )
    parser.add_argument(
        "--obs-noise-velocity",
        type=float,
        default=0.1,
        help="Noise std for velocity observation",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for training",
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
        default=100000,
        help="Save checkpoint every N timesteps",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    # Resume
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to existing RL model to resume training",
    )

    # Seed
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )

    # Rendering
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable rendering (all envs in 2xN grid)",
    )

    return parser.parse_args()


def make_env(env_id: int, args: argparse.Namespace, render_mode: str | None = None):
    """Create a single environment instance."""
    def _init():
        from drone_racing.sim.env import DroneRacingSimEnv

        seed = args.seed + env_id if args.seed is not None else None

        env = DroneRacingSimEnv(
            render_mode=render_mode,
            track=args.track,
            random_track_gates=args.random_track_gates,
            domain_rand=args.domain_rand,
            max_steps=args.max_episode_steps,
            obs_noise_pose=args.obs_noise_pose,
            obs_noise_velocity=args.obs_noise_velocity,
            seed=seed,
        )
        return env

    return _init


def main() -> int:
    """Main training entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("MonoRace-Style Drone Racing Simulator - RL Training")
    logger.info("=" * 60)

    # Import dependencies
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
        from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    except ImportError:
        logger.error(
            "stable-baselines3 not installed. Run:\n"
            "pip install stable-baselines3"
        )
        return 1

    # Create vectorized environments
    # Keep all envs even when rendering (grid display in callback)
    n_envs = args.n_envs
    render_mode = "rgb_array" if args.render else None

    logger.info(f"Creating {n_envs} parallel environments...")
    logger.info(f"  Track: {args.track}")
    logger.info(f"  Domain randomization: {args.domain_rand}")
    logger.info(f"  Max episode steps: {args.max_episode_steps}")
    if args.render:
        logger.info(f"  Render mode: {render_mode} (all {n_envs} envs in grid)")

    env_fns = [make_env(i, args, render_mode=render_mode) for i in range(n_envs)]

    if n_envs == 1:
        # Single env
        env = DummyVecEnv(env_fns)
    else:
        # Parallel environments for throughput (even when rendering)
        env = SubprocVecEnv(env_fns)

    # Import mHC policy
    from drone_racing.rl import mHCActorCriticPolicy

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
            mHCActorCriticPolicy,
            env,
            policy_kwargs=dict(
                hidden_dim=256,
                num_streams=4,
                num_layers=3,
            ),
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
            tensorboard_log="logs/sim_rl_tensorboard",
        )

        # Load BC weights for warm-start
        load_bc_weights_into_ppo(model, BC_CHECKPOINT, logger)

    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_interval // n_envs,  # Adjust for vec env
        save_path="checkpoints/sim_rl",
        name_prefix="ppo_sim",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    time_callback = SimTimeTrackingCallback(
        save_path="checkpoints/sim_rl",
        save_freq=args.save_interval // n_envs,
        verbose=1,
    )

    curriculum_callback = SimCurriculumCallback(
        eval_freq=args.save_interval // n_envs,
        success_threshold=0.8,
        save_on_advance=True,
        verbose=1,
    )

    callback_list = [checkpoint_callback, time_callback, curriculum_callback]
    if args.render:
        callback_list.append(RenderCallback(render_freq=1))
    callbacks = CallbackList(callback_list)

    # Ensure directories exist
    Path("checkpoints/sim_rl").mkdir(parents=True, exist_ok=True)
    Path("logs/sim_rl_tensorboard").mkdir(parents=True, exist_ok=True)

    # Benchmark throughput (skip when rendering - matplotlib is slow)
    if args.render:
        logger.info("Skipping benchmark (rendering enabled)")
        throughput = None

        # Show initial position for 5 seconds before training starts
        import cv2
        logger.info("Showing initial spawn position for 5 seconds...")
        obs = env.reset()
        # Call render directly on each env (no stepping needed)
        frames = env.env_method('render')
        frames = [f for f in frames if f is not None]
        if frames:
            # Make grid (same as RenderCallback)
            n = len(frames)
            cols = (n + 1) // 2
            rows = 2 if n > 1 else 1
            h, w = frames[0].shape[:2]
            target_h, target_w = h * 2 // 5, w * 2 // 5  # 40% of original
            resized = [cv2.resize(f, (target_w, target_h)) for f in frames]
            while len(resized) < rows * cols:
                resized.append(np.zeros((target_h, target_w, 3), dtype=np.uint8))
            grid_rows = []
            for r in range(rows):
                row_frames = resized[r * cols : (r + 1) * cols]
                grid_rows.append(np.hstack(row_frames))
            grid = np.vstack(grid_rows)
            cv2.imshow("Initial Position (5s)", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            cv2.waitKey(5000)
            cv2.destroyWindow("Initial Position (5s)")
        # Reset again for clean start
        env.reset()
    else:
        logger.info("Benchmarking environment throughput...")
        obs = env.reset()
        start = time.time()
        for _ in range(1000):
            # VecEnv expects [n_envs, action_dim] shape
            actions = np.array([env.action_space.sample() for _ in range(n_envs)])
            obs, reward, done, info = env.step(actions)
        elapsed = time.time() - start
        throughput = 1000 * n_envs / elapsed
        logger.info(f"  Throughput: {throughput:,.0f} steps/second")

    # Start training
    logger.info("=" * 60)
    logger.info(f"Starting training for {args.timesteps:,} timesteps...")
    if throughput:
        logger.info(f"  Expected time at {throughput:,.0f} steps/sec: {args.timesteps / throughput / 3600:.1f} hours")
    logger.info("=" * 60)

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=args.log_interval,
            progress_bar=True,
            reset_num_timesteps=not args.resume,
        )

        # Save final model
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
        logger.info(f"Model saved to: {save_path}")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        interrupt_path = Path(args.save_path).with_suffix(".interrupted.zip")
        model.save(interrupt_path)
        logger.info(f"Interrupted model saved to: {interrupt_path}")

    finally:
        env.close()

    logger.info("Training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
