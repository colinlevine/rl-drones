#!/usr/bin/env python3
"""Multi-track curriculum training.

Trains sequentially on multiple tracks, carrying best checkpoint forward.
Uses gates_passed as primary metric since rewards vary by track difficulty.

Usage:
    python scripts/train_multi_track.py              # Resume or start
    python scripts/train_multi_track.py --clean      # Backup & start fresh
    python scripts/train_multi_track.py --monitor    # With visualization
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Track order (complexity progression)
TRACKS = ["circle", "figure8", "split_s", "oval", "random"]
STEPS_PER_TRACK = 100_000_000
BASE_DIR = Path("checkpoints/sim_rl/multi_track")
BACKUP_DIR = Path("checkpoints/backup_pre_multitrack")
OLD_CHECKPOINT_DIR = Path("checkpoints/sim_rl")
OLD_LOG_DIR = Path("logs/sim_rl_tensorboard")


def backup_and_clean():
    """Backup entire existing training run and clean up for fresh start."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / timestamp
    backup_path.mkdir(parents=True, exist_ok=True)

    # Backup entire checkpoint directory (preserves full circle run)
    if OLD_CHECKPOINT_DIR.exists():
        dest = backup_path / "sim_rl"
        shutil.move(str(OLD_CHECKPOINT_DIR), str(dest))
        print(f"Backed up: {OLD_CHECKPOINT_DIR} -> {dest}")

    # Backup tensorboard logs
    if OLD_LOG_DIR.exists():
        dest = backup_path / "sim_rl_tensorboard"
        shutil.move(str(OLD_LOG_DIR), str(dest))
        print(f"Backed up: {OLD_LOG_DIR} -> {dest}")

    # Also clean multi_track if starting completely fresh
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
        print(f"Removed: {BASE_DIR}")

    print(f"\nBackup complete: {backup_path}")
    print("Contents:")
    for p in backup_path.iterdir():
        print(f"  - {p.name}/")


def run_training(track: str, steps: int, resume_from: Path | None, monitor: bool) -> int:
    """Run training for a single track."""
    track_dir = BASE_DIR / track
    track_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "scripts/train_rl_sim.py",
        "--timesteps", str(steps),
        "--track", track,
        "--save-path", str(track_dir / "ppo_sim"),
    ]

    if resume_from and resume_from.exists():
        # Load weights but reset timestep counter for fresh training on new track
        cmd.extend(["--resume", str(resume_from), "--reset-timesteps"])

    if monitor:
        cmd.append("--monitor-env")

    print(f"\n{'='*60}")
    print(f"Track {TRACKS.index(track)+1}/{len(TRACKS)}: {track}")
    print(f"Target: {steps:,} steps")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    return subprocess.run(cmd).returncode


def get_best_checkpoint(track_dir: Path) -> Path:
    """Get best checkpoint from track directory."""
    return track_dir / "ppo_sim_best.zip"


def load_track_metrics(track_dir: Path) -> dict:
    """Load training metrics for a track."""
    metadata_file = track_dir / "training_metadata.json"
    if metadata_file.exists():
        return json.loads(metadata_file.read_text())
    return {}


def main():
    parser = argparse.ArgumentParser(description="Multi-track curriculum training")
    parser.add_argument("--clean", action="store_true",
                        help="Backup existing checkpoints and start fresh")
    parser.add_argument("--monitor", action="store_true",
                        help="Enable visual monitoring of env 0")
    parser.add_argument("--tracks", nargs="+", default=TRACKS,
                        help=f"Tracks to train on (default: {TRACKS})")
    parser.add_argument("--steps-per-track", type=int, default=STEPS_PER_TRACK,
                        help=f"Steps per track (default: {STEPS_PER_TRACK:,})")
    args = parser.parse_args()

    if args.clean:
        backup_and_clean()

    BASE_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    resume_from = None
    cumulative_steps = 0

    for track in args.tracks:
        cumulative_steps += args.steps_per_track
        track_dir = BASE_DIR / track

        # Check if this track was already completed
        best_ckpt = get_best_checkpoint(track_dir)
        if best_ckpt.exists():
            print(f"\nSkipping {track} (already completed): {best_ckpt}")
            resume_from = best_ckpt
            results[track] = {
                "checkpoint": str(best_ckpt),
                "cumulative_steps": cumulative_steps,
                "metrics": load_track_metrics(track_dir),
                "skipped": True,
            }
            continue

        # Run training
        returncode = run_training(
            track=track,
            steps=args.steps_per_track,
            resume_from=resume_from,
            monitor=args.monitor,
        )

        if returncode != 0:
            print(f"\nTraining failed on {track} (exit code {returncode})")
            break

        # Record results
        results[track] = {
            "checkpoint": str(best_ckpt),
            "cumulative_steps": cumulative_steps,
            "metrics": load_track_metrics(track_dir),
        }

        # Carry forward best checkpoint
        resume_from = best_ckpt
        print(f"\nCompleted {track}: {best_ckpt}")

    # Copy final best to "final" folder
    final_dir = BASE_DIR / "final"
    final_dir.mkdir(exist_ok=True)
    if resume_from and resume_from.exists():
        final_path = final_dir / "ppo_sim_best.zip"
        shutil.copy2(resume_from, final_path)
        print(f"\nFinal policy saved: {final_path}")

    # Save summary
    summary = {
        "tracks": args.tracks,
        "steps_per_track": args.steps_per_track,
        "total_steps": cumulative_steps,
        "results": results,
        "final_checkpoint": str(final_dir / "ppo_sim_best.zip"),
        "completed_at": datetime.now().isoformat(),
    }
    summary_path = BASE_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\n{'='*60}")
    print(f"Summary saved: {summary_path}")
    print(f"Final policy: {final_dir / 'ppo_sim_best.zip'}")
    print(f"Total steps: {cumulative_steps:,}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
