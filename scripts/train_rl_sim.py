#!/usr/bin/env python3
"""Training script for MonoRace-style drone racing simulator.

Trains a PPO agent in the high-throughput GPU-batched physics simulator.
No external dependencies (DCL, gamepad, etc.) required.

Features:
    - ~50k steps/sec PPO training with 8192 envs (1B steps in ~5.5 hours)
    - Environment stepping: ~700k steps/sec
    - BC warm-start from behavioral cloning policy
    - Curriculum learning with automatic stage advancement
    - Same 150D observation space as real perception pipeline

Usage:
    python scripts/train_rl_sim.py                      # 1B steps, 8192 envs (~5.5 hrs)
    python scripts/train_rl_sim.py --timesteps 100000000  # 100M steps (~33 min)
    python scripts/train_rl_sim.py --cpu --n-envs 8     # CPU fallback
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
                save_path: str = "checkpoints/sim_rl",
                verbose: int = 0,
            ):
                super().__init__(verbose)
                self.eval_freq = eval_freq
                self.success_threshold = success_threshold
                self.save_on_advance = save_on_advance
                self.save_path = Path(save_path)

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
                        self._episode_rewards.append(ep_info.get("r", 0))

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
                        path = self.save_path / f"ppo_stage{self._current_stage}.zip"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        self.model.save(str(path))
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
        default=1_000_000_000,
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
        default=8192,
        help="Number of parallel environments (GPU batch size). RTX 4070 sweet spot: 8192-16384",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU environments with SubprocVecEnv (slower, for debugging)",
    )
    parser.add_argument(
        "--monitor-env",
        action="store_true",
        help="Render env 0 for visual monitoring (3D + POV view)",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="circle",
        choices=["circle", "oval", "figure8", "split_s", "random", "straight", "drl"],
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

    # Reward settings
    parser.add_argument(
        "--gate-reward",
        type=float,
        default=50.0,
        help="Reward for passing through a gate",
    )
    parser.add_argument(
        "--crash-penalty",
        type=float,
        default=-50.0,
        help="Penalty for crashing",
    )
    parser.add_argument(
        "--progress-scale",
        type=float,
        default=10.0,
        help="Scale for progress reward toward gate",
    )
    parser.add_argument(
        "--smooth-lambda",
        type=float,
        default=0.05,
        help="Weight for action smoothness penalty",
    )
    parser.add_argument(
        "--velocity-scale",
        type=float,
        default=0.5,
        help="Scale for velocity-toward-gate reward",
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
        default=128,
        help="Steps per rollout buffer update (128 * 8192 envs = ~1M samples)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="Minibatch size (8192 with 1M rollout = ~1.3k gradient steps/update)",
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
    parser.add_argument(
        "--reset-timesteps",
        action="store_true",
        help="Reset timestep counter when resuming (for multi-track training)",
    )

    # Seed
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )

    # Benchmark
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run throughput benchmark before training",
    )

    return parser.parse_args()


def make_env(env_id: int, args: argparse.Namespace, render_mode: str | None = None):
    """Create a single environment instance."""
    def _init():
        from rl_drones.sim.env import DroneRacingSimEnv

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


class MonitorEnvCallback:
    """Callback to render env 0 during training."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback
        import cv2

        class _MonitorEnvCallback(BaseCallback):
            def __init__(self, gpu_env, render_freq: int = 1, verbose: int = 0):
                super().__init__(verbose)
                self.gpu_env = gpu_env
                self.render_freq = render_freq
                self._window_created = False

            def _on_step(self) -> bool:
                if self.n_calls % self.render_freq == 0:
                    frame = self.gpu_env.render_monitor()
                    if frame is not None:
                        cv2.imshow("Monitor Env 0", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                        cv2.waitKey(1)
                        self._window_created = True
                return True

            def _on_training_end(self) -> None:
                if self._window_created:
                    import cv2
                    cv2.destroyAllWindows()

        return _MonitorEnvCallback(*args, **kwargs)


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

    n_envs = args.n_envs
    use_gpu = not args.cpu and args.device == "cuda"

    logger.info(f"Creating {n_envs} parallel environments...")
    logger.info(f"  Track: {args.track}")
    logger.info(f"  Domain randomization: {args.domain_rand}")
    logger.info(f"  Max episode steps: {args.max_episode_steps}")
    logger.info(f"  Backend: {'GPU (batched)' if use_gpu else 'CPU (SubprocVecEnv)'}")

    # Store GPU env reference for monitor callback
    gpu_env = None

    if use_gpu:
        # GPU-batched environment (default, much faster)
        try:
            import torch
            if not torch.cuda.is_available():
                logger.warning("CUDA not available, falling back to CPU")
                use_gpu = False
        except ImportError:
            logger.warning("PyTorch not available, falling back to CPU")
            use_gpu = False

    if use_gpu:
        from rl_drones.sim.env import DroneRacingSimEnvTorch, SB3VecEnvWrapper

        gpu_env = DroneRacingSimEnvTorch(
            num_envs=n_envs,
            device="cuda",
            track=args.track,
            random_track_gates=args.random_track_gates,
            domain_rand=args.domain_rand,
            max_steps=args.max_episode_steps,
            obs_noise_pose=args.obs_noise_pose,
            obs_noise_velocity=args.obs_noise_velocity,
            gate_reward=args.gate_reward,
            crash_penalty=args.crash_penalty,
            progress_scale=args.progress_scale,
            smooth_lambda=args.smooth_lambda,
            velocity_scale=args.velocity_scale,
            seed=args.seed,
        )

        # Enable monitor if requested
        if args.monitor_env:
            gpu_env.enable_monitor_env(env_idx=0)
            logger.info("  Monitor: env 0 rendering enabled")

        # Wrap for SB3 compatibility
        env = SB3VecEnvWrapper(gpu_env)
    else:
        # CPU fallback with SubprocVecEnv
        env_fns = [make_env(i, args, render_mode=None) for i in range(n_envs)]

        if n_envs == 1:
            env = DummyVecEnv(env_fns)
        else:
            env = SubprocVecEnv(env_fns)

    # Import mHC policy
    from rl_drones.rl import mHCActorCriticPolicy
    from rl_drones.rl.custom_policy import load_ppo_checkpoint

    # Create or load model
    if args.resume:
        logger.info(f"Resuming from: {args.resume}")
        model = load_ppo_checkpoint(args.resume, env=env, device=args.device)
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

    # Setup callbacks with checkpoint cleanup (keep last 10)
    def cleanup_old_checkpoints(save_path: str, prefix: str, keep_last: int = 10):
        """Remove old checkpoints, keeping only the most recent ones."""
        import glob
        checkpoints = sorted(
            glob.glob(f"{save_path}/{prefix}_*_steps.zip"),
            key=lambda x: int(x.split("_")[-2])  # Extract step number
        )
        if len(checkpoints) > keep_last:
            for old_ckpt in checkpoints[:-keep_last]:
                try:
                    Path(old_ckpt).unlink()
                except OSError:
                    pass

    class CleanupCheckpointCallback(CheckpointCallback):
        """CheckpointCallback that keeps only the last N checkpoints + saves best."""
        def __init__(self, *args, keep_last: int = 10, **kwargs):
            super().__init__(*args, **kwargs)
            self.keep_last = keep_last
            self.best_mean_reward = -float("inf")
            self._episode_rewards: list[float] = []

        def _on_step(self) -> bool:
            # Track episode rewards
            infos = self.locals.get("infos", [])
            for info in infos:
                if "episode" in info:
                    self._episode_rewards.append(info["episode"].get("r", 0))

            result = super()._on_step()
            if self.n_calls % self.save_freq == 0:
                cleanup_old_checkpoints(self.save_path, self.name_prefix, self.keep_last)
                # Check if this is best so far
                if len(self._episode_rewards) >= 100:
                    mean_reward = np.mean(self._episode_rewards[-100:])
                    if mean_reward > self.best_mean_reward:
                        self.best_mean_reward = mean_reward
                        best_path = Path(self.save_path) / "ppo_sim_best.zip"
                        self.model.save(best_path)
                        if self.verbose > 0:
                            logger.info(f"New best model! Mean reward: {mean_reward:.1f} -> {best_path}")
            return result

    # Use parent directory of --save-path for checkpoint storage
    checkpoint_dir = str(Path(args.save_path).parent)

    checkpoint_callback = CleanupCheckpointCallback(
        save_freq=args.save_interval // n_envs,  # Adjust for vec env
        save_path=checkpoint_dir,
        name_prefix="ppo_sim",
        save_replay_buffer=False,
        save_vecnormalize=False,
        keep_last=10,
    )

    time_callback = SimTimeTrackingCallback(
        save_path=checkpoint_dir,
        save_freq=args.save_interval // n_envs,
        verbose=1,
    )

    curriculum_callback = SimCurriculumCallback(
        eval_freq=args.save_interval // n_envs,
        success_threshold=0.8,
        save_on_advance=True,
        save_path=checkpoint_dir,
        verbose=1,
    )

    callback_list = [checkpoint_callback, time_callback, curriculum_callback]
    if args.monitor_env and gpu_env is not None:
        callback_list.append(MonitorEnvCallback(gpu_env, render_freq=1))
    callbacks = CallbackList(callback_list)

    # Ensure directories exist
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path("logs/sim_rl_tensorboard").mkdir(parents=True, exist_ok=True)

    # Optional throughput benchmark
    throughput = None
    if args.benchmark:
        logger.info("Benchmarking environment throughput...")
        obs = env.reset()

        # Warmup for GPU
        if use_gpu:
            import torch
            actions = np.random.uniform(-1, 1, (n_envs, 4)).astype(np.float32)
            for _ in range(100):
                env.step(actions)
            torch.cuda.synchronize()

        start = time.time()
        n_bench_steps = 1000
        for _ in range(n_bench_steps):
            actions = np.random.uniform(-1, 1, (n_envs, 4)).astype(np.float32)
            obs, reward, done, info = env.step(actions)

        if use_gpu:
            import torch
            torch.cuda.synchronize()

        elapsed = time.time() - start
        throughput = n_bench_steps * n_envs / elapsed
        logger.info(f"  Throughput: {throughput:,.0f} steps/second")

    # Start training
    logger.info("=" * 60)

    # Determine starting timesteps for progress bar
    if args.resume and not args.reset_timesteps:
        starting_timesteps = model.num_timesteps
        remaining = args.timesteps - starting_timesteps
        logger.info(f"Resuming from {starting_timesteps:,} / {args.timesteps:,} timesteps...")
        logger.info(f"Remaining: {remaining:,} timesteps")
    else:
        starting_timesteps = 0
        if args.resume:
            logger.info(f"Loading weights from checkpoint, training fresh {args.timesteps:,} timesteps...")
        else:
            logger.info(f"Starting training for {args.timesteps:,} timesteps...")

    if throughput:
        logger.info(f"  Env stepping at {throughput:,.0f} steps/sec (PPO training will be slower)")
    logger.info("=" * 60)

    # Custom progress bar that handles resume correctly
    from tqdm import tqdm
    pbar = tqdm(
        initial=starting_timesteps,
        total=args.timesteps,
        unit=" steps",
        unit_scale=False,
        desc="Training",
        bar_format="{percentage:3.0f}% |{bar}| {n:,}/{total:,} [{elapsed}<{remaining}, {rate_fmt}]",
    )
    last_timesteps = starting_timesteps

    class ProgressBarCallback:
        def __new__(cls, pbar, *args, **kwargs):
            from stable_baselines3.common.callbacks import BaseCallback

            class _ProgressBarCallback(BaseCallback):
                def __init__(self, pbar):
                    super().__init__()
                    self.pbar = pbar
                    self.last_timesteps = pbar.n

                def _on_step(self) -> bool:
                    try:
                        self.pbar.update(self.num_timesteps - self.last_timesteps)
                    except TypeError:
                        # tqdm can fail at 100% when rate_fmt is None
                        pass
                    self.last_timesteps = self.num_timesteps
                    return True

                def _on_training_end(self):
                    try:
                        self.pbar.close()
                    except TypeError:
                        pass

            return _ProgressBarCallback(pbar)

    callback_list.append(ProgressBarCallback(pbar))
    callbacks = CallbackList(callback_list)

    try:
        # Reset timesteps if: not resuming, OR explicitly requested via --reset-timesteps
        reset_timesteps = (not args.resume) or args.reset_timesteps
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=args.log_interval,
            progress_bar=False,  # Use our custom progress bar
            reset_num_timesteps=reset_timesteps,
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
        # Force OpenCV cleanup
        try:
            import cv2
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass
        # Force CUDA cleanup
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    logger.info("Training complete!")

    # Force exit - some SB3/PyTorch threads don't exit cleanly
    import os
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
