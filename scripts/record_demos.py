#!/usr/bin/env python3
"""Headless demo GIF recorder for the quadrotor racing simulator.

Renders polished 3D + onboard POV camera rollouts using the simulator's
built-in monitor renderer, adds a clean telemetry header banner, and exports
palette-optimized GIFs suitable for documentation and portfolio display.

Usage:
    python scripts/record_demos.py --all-defaults
    python scripts/record_demos.py \\
        --checkpoint checkpoints/sim_rl/multi_track/circle/ppo_sim_best.zip \\
        --track circle --output assets/sim/circle.gif
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rl_drones.rl.custom_policy import load_ppo_checkpoint
from rl_drones.sim import DroneRacingSimEnv

logger = logging.getLogger(__name__)

TRACK_CHOICES = ["circle", "oval", "figure8", "split_s", "random", "straight", "drl"]

TRACK_DISPLAY_NAMES = {
    "circle": "CIRCLE TRACK",
    "split_s": "SPLIT-S TRACK",
    "oval": "OVAL TRACK",
    "figure8": "FIGURE-8 TRACK",
    "random": "RANDOM TRACK",
    "straight": "STRAIGHT TRACK",
    "drl": "DRL TRACK",
}


@dataclass(frozen=True)
class DemoSpec:
    """Configuration for a single showcase recording."""

    track: str
    checkpoint: str
    output: str
    steps: int
    stride: int
    fps: int = 15
    seed: int = 42


# Exact 1.0x real-time defaults: control_dt=0.02s, stride=4 -> 80ms/frame (12.5 fps).
# GIF frame delays are quantized to 10ms centiseconds, so 80ms is exact 1.00x real time.
DEFAULT_SHOWCASE_SPECS: tuple[DemoSpec, ...] = (
    DemoSpec(
        track="circle",
        checkpoint="checkpoints/sim_rl/multi_track/circle/ppo_sim_best.zip",
        output="assets/sim/circle.gif",
        steps=360,
        stride=4,
        fps=0,
        seed=42,
    ),
    DemoSpec(
        track="split_s",
        checkpoint="checkpoints/sim_rl/multi_track/split_s/ppo_sim_best.zip",
        output="assets/sim/split_s.gif",
        steps=320,
        stride=4,
        fps=0,
        seed=42,
    ),
    DemoSpec(
        track="oval",
        checkpoint="checkpoints/sim_rl/multi_track/oval/ppo_sim_best.zip",
        output="assets/sim/oval.gif",
        steps=320,
        stride=4,
        fps=0,
        seed=42,
    ),
    DemoSpec(
        track="figure8",
        checkpoint="checkpoints/sim_rl/multi_track/figure8/ppo_sim_best.zip",
        output="assets/sim/figure8.gif",
        steps=400,
        stride=4,
        fps=0,
        seed=42,
    ),
)


@dataclass
class FrameTelemetry:
    """Per-frame simulation telemetry."""

    step: int
    total_steps: int
    elapsed_s: float
    gates_passed: int
    gates_total: int
    speed_mps: float


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a portable TrueType font bundled with matplotlib, with safe fallback."""
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if mono:
        candidates = (
            ["DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"]
            if bold
            else ["DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"]
        )
    else:
        candidates = (
            ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
            if bold
            else ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf"]
        )

    for name in candidates:
        font_path = font_dir / name
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)

    return ImageFont.load_default()


def _find_contiguous_bands(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start, end_exclusive) spans where 1D boolean mask is True."""
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for idx, val in enumerate(mask):
        if val and not in_band:
            start = idx
            in_band = True
        elif not val and in_band:
            bands.append((start, idx))
            in_band = False
    if in_band:
        bands.append((start, len(mask)))
    return bands


def _compute_panel_crops(
    frames: list[np.ndarray],
    white_threshold: int = 248,
    pad: int = 10,
) -> tuple[tuple[int, int, int, int], Optional[tuple[int, int, int, int]]]:
    """Compute fixed union crop boxes (x0, y0, x1, y1) for 3D and POV panels.

    Using a single union box across all frames guarantees zero frame-to-frame
    jitter while tightly trimming excess matplotlib margins.
    """
    h, w, _ = frames[0].shape
    union_nonwhite = np.zeros((h, w), dtype=bool)
    for frame in frames:
        union_nonwhite |= np.any(frame < white_threshold, axis=-1)

    row_has = union_nonwhite.any(axis=1)
    bands = _find_contiguous_bands(row_has)
    if not bands:
        return (0, 0, w, h), None

    # Locate the widest vertical whitespace gap separating top 3D view and bottom POV view
    split_y: Optional[int] = None
    best_gap = 0
    for (a0, a1), (b0, b1) in zip(bands, bands[1:]):
        gap = b0 - a1
        # Expect the subplot separator in the lower-middle portion of the figure
        if gap > best_gap and int(h * 0.45) <= a1 <= int(h * 0.72):
            best_gap = gap
            split_y = (a1 + b0) // 2

    def _bbox_for_region(mask_2d: np.ndarray, y_offset: int, drop_isolated_title: bool) -> Optional[tuple[int, int, int, int]]:
        reg_rows = mask_2d.any(axis=1)
        reg_bands = _find_contiguous_bands(reg_rows)
        if not reg_bands:
            return None

        # Drop isolated top matplotlib title ("Drone Racing Simulation") since we draw a clean header banner
        if drop_isolated_title and len(reg_bands) >= 2:
            first_h = reg_bands[0][1] - reg_bands[0][0]
            gap_after_first = reg_bands[1][0] - reg_bands[0][1]
            if first_h < 35 and gap_after_first > 25:
                reg_bands = reg_bands[1:]

        y0 = max(0, reg_bands[0][0] - pad) + y_offset
        y1 = min(mask_2d.shape[0], reg_bands[-1][1] + pad) + y_offset
        sub = mask_2d[reg_bands[0][0] : reg_bands[-1][1], :]
        cols = np.where(sub.any(axis=0))[0]
        if len(cols) == 0:
            return None
        x0 = max(0, int(cols[0]) - pad)
        x1 = min(w, int(cols[-1]) + 1 + pad)
        return (x0, y0, x1, y1)

    if split_y is not None and best_gap >= 30:
        box_3d = _bbox_for_region(union_nonwhite[:split_y, :], 0, drop_isolated_title=True)
        box_pov = _bbox_for_region(union_nonwhite[split_y:, :], split_y, drop_isolated_title=False)
        if box_3d is not None and box_pov is not None:
            return box_3d, box_pov

    # Fallback: single tightly cropped region
    full_box = _bbox_for_region(union_nonwhite, 0, drop_isolated_title=False)
    return full_box or (0, 0, w, h), None


def _compose_frame(
    raw_frame: np.ndarray,
    telemetry: FrameTelemetry,
    track: str,
    box_3d: tuple[int, int, int, int],
    box_pov: Optional[tuple[int, int, int, int]],
    target_width: int,
) -> Image.Image:
    """Crop, lay out 3D + POV panels side by side, add dark header banner, and resize."""
    x0, y0, x1, y1 = box_3d
    panel_3d = Image.fromarray(raw_frame[y0:y1, x0:x1])

    if box_pov is not None:
        px0, py0, px1, py1 = box_pov
        panel_pov = Image.fromarray(raw_frame[py0:py1, px0:px1])

        # Scale POV panel cleanly so it is crisp and balanced next to the 3D plot
        desired_pov_h = int(round(panel_3d.height * 0.80))
        pov_scale = desired_pov_h / max(1, panel_pov.height)
        pov_w = max(1, int(round(panel_pov.width * pov_scale)))
        pov_h = max(1, int(round(panel_pov.height * pov_scale)))
        panel_pov = panel_pov.resize((pov_w, pov_h), Image.Resampling.LANCZOS)

        outer_pad = 12
        divider_gap = 14
        body_h = max(panel_3d.height, panel_pov.height) + 2 * outer_pad
        body_w = outer_pad + panel_3d.width + divider_gap + panel_pov.width + outer_pad

        body = Image.new("RGB", (body_w, body_h), (255, 255, 255))
        y_3d = (body_h - panel_3d.height) // 2
        y_pov = (body_h - panel_pov.height) // 2
        body.paste(panel_3d, (outer_pad, y_3d))

        # Subtle vertical divider between 3D view and POV camera
        div_x = outer_pad + panel_3d.width + divider_gap // 2
        body_draw = ImageDraw.Draw(body)
        body_draw.line([(div_x, outer_pad + 6), (div_x, body_h - outer_pad - 6)], fill=(226, 232, 240), width=2)

        body.paste(panel_pov, (outer_pad + panel_3d.width + divider_gap, y_pov))
    else:
        body = panel_3d

    # Resize body to target_width first so header banner typography is pixel-crisp at final resolution
    scale = target_width / body.width
    final_body_h = max(1, int(round(body.height * scale)))
    body_resized = body.resize((target_width, final_body_h), Image.Resampling.LANCZOS)

    # Dark slate header banner
    banner_h = 38
    accent_h = 2
    canvas = Image.new("RGB", (target_width, banner_h + accent_h + final_body_h), (15, 23, 42))
    canvas.paste(body_resized, (0, banner_h + accent_h))

    draw = ImageDraw.Draw(canvas)
    # Subtle emerald accent bar under header
    draw.rectangle([(0, banner_h), (target_width, banner_h + accent_h)], fill=(16, 185, 129))

    title_font = _load_font(size=14, bold=True, mono=False)
    metric_font = _load_font(size=12, bold=False, mono=True)
    metric_bold = _load_font(size=12, bold=True, mono=True)

    # Left: track title
    track_label = TRACK_DISPLAY_NAMES.get(track, f"{track.upper()} TRACK")
    draw.text((14, banner_h // 2), track_label, fill=(248, 250, 252), font=title_font, anchor="lm")

    # Right: structured telemetry readout
    segments: list[tuple[str, tuple[int, int, int], ImageFont.FreeTypeFont | ImageFont.ImageFont]] = [
        (f"t={telemetry.elapsed_s:4.1f}s", (203, 213, 225), metric_font),
        ("  |  ", (71, 85, 105), metric_font),
        (f"Step {telemetry.step:3d}/{telemetry.total_steps}", (203, 213, 225), metric_font),
        ("  |  ", (71, 85, 105), metric_font),
        (f"Gates: {telemetry.gates_passed:2d}", (52, 211, 153), metric_bold),
        ("  |  ", (71, 85, 105), metric_font),
        (f"{telemetry.speed_mps:4.1f} m/s", (56, 189, 248), metric_bold),
    ]

    total_w = 0
    widths: list[int] = []
    for text, _, font in segments:
        bbox = draw.textbbox((0, 0), text, font=font)
        seg_w = bbox[2] - bbox[0]
        widths.append(seg_w)
        total_w += seg_w

    cursor_x = max(165, target_width - 14 - total_w)
    cy = banner_h // 2
    for (text, color, font), seg_w in zip(segments, widths):
        draw.text((cursor_x, cy), text, fill=color, font=font, anchor="lm")
        cursor_x += seg_w

    return canvas


def _save_optimized_gif(
    images: list[Image.Image],
    output_path: Path,
    duration_ms: int,
    colors: int = 224,
    use_convert: bool = True,
) -> Path:
    """Quantize frames with a shared adaptive palette and save an optimized GIF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(10, int(round(duration_ms / 10.0)) * 10)

    # Build a representative global palette using FASTOCTREE so rare accent
    # colors (orange/lime gates, purple trajectory, cyan velocity, HUD text)
    # stay vibrant while flat backgrounds stay noise-free.
    sample_indices = np.linspace(0, len(images) - 1, min(16, len(images)), dtype=int)
    sample_w, sample_h = images[0].size
    cols = 4
    rows = int(np.ceil(len(sample_indices) / cols))
    sheet = Image.new("RGB", (sample_w * cols, sample_h * rows), (255, 255, 255))
    for i, frame_idx in enumerate(sample_indices):
        r, c = divmod(i, cols)
        sheet.paste(images[int(frame_idx)], (c * sample_w, r * sample_h))

    palette_img = sheet.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)

    quantized_frames = [
        img.quantize(palette=palette_img, dither=Image.Dither.NONE)
        for img in images
    ]

    quantized_frames[0].save(
        output_path,
        save_all=True,
        append_images=quantized_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )

    convert_bin = shutil.which("convert")
    if use_convert and convert_bin is not None:
        before_bytes = output_path.stat().st_size
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent, suffix=".gif", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [convert_bin, str(output_path), "-coalesce", "-layers", "Optimize", str(tmp_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            after_bytes = tmp_path.stat().st_size
            if 0 < after_bytes < before_bytes:
                tmp_path.replace(output_path)
            else:
                tmp_path.unlink(missing_ok=True)
        except subprocess.SubprocessError:
            tmp_path.unlink(missing_ok=True)

    return output_path


def record_demo(
    checkpoint: str,
    track: str,
    output: str,
    steps: int = 300,
    stride: int = 3,
    fps: int = 15,
    width: int = 680,
    seed: int = 42,
    device: str = "cpu",
    colors: int = 224,
) -> dict[str, object]:
    """Run a deterministic policy rollout and export a polished simulator GIF."""
    if width > 720:
        logger.warning("Requested width %d exceeds 720 px; clamping to 720 px.", width)
        width = 720

    logger.info("Loading checkpoint %s on %s...", checkpoint, device)
    model = load_ppo_checkpoint(checkpoint, device=device)

    env = DroneRacingSimEnv(
        num_envs=1,
        track=track,
        max_steps=steps + 100,
        seed=seed,
        device=device,
    )
    env.enable_monitor_env(env_idx=0)

    raw_frames: list[np.ndarray] = []
    telemetries: list[FrameTelemetry] = []

    obs, _ = env.reset()
    obs = obs[0]
    gates_total = len(env.gates)
    gates_passed = 0
    crashed = False
    speeds: list[float] = []

    try:
        for step in range(1, steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action[np.newaxis, :])
            obs = obs[0]

            vel = env.dynamics.velocity[0].detach().cpu().numpy()
            speed = float(np.linalg.norm(vel))
            speeds.append(speed)

            if bool(terminated[0]):
                crashed = True
                logger.warning("Drone terminated early on track=%s at step %d!", track, step)
                break

            gates_passed = int(info["gates_passed"][0])

            if step == 1 or step % stride == 0:
                frame = env.render_monitor()
                if frame is not None:
                    raw_frames.append(frame)
                    telemetries.append(
                        FrameTelemetry(
                            step=step,
                            total_steps=steps,
                            elapsed_s=step * env.control_dt,
                            gates_passed=gates_passed,
                            gates_total=gates_total,
                            speed_mps=speed,
                        )
                    )

            if bool(truncated[0]):
                break
    finally:
        env.close()

    if not raw_frames:
        raise RuntimeError(f"No frames rendered for track={track}.")

    box_3d, box_pov = _compute_panel_crops(raw_frames)
    composed_frames = [
        _compose_frame(frame, tel, track, box_3d, box_pov, target_width=width)
        for frame, tel in zip(raw_frames, telemetries)
    ]

    output_path = Path(output)
    # fps <= 0 means exact 1.0x real time (stride * control_dt in milliseconds)
    if fps <= 0:
        duration_ms = max(10, int(round(stride * env.control_dt * 1000.0 / 10.0)) * 10)
        effective_fps = round(1000.0 / duration_ms, 2)
    else:
        duration_ms = max(10, int(round(1000.0 / fps / 10.0)) * 10)
        effective_fps = round(1000.0 / duration_ms, 2)
    _save_optimized_gif(composed_frames, output_path, duration_ms=duration_ms, colors=colors)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    duration_s = len(composed_frames) * (duration_ms / 1000.0)
    final_w, final_h = composed_frames[0].size
    laps = gates_passed / max(1, gates_total)

    stats = {
        "track": track,
        "output": str(output_path),
        "width": final_w,
        "height": final_h,
        "frames": len(composed_frames),
        "fps": effective_fps,
        "duration_s": round(duration_s, 2),
        "size_mb": round(size_mb, 2),
        "gates_passed": gates_passed,
        "gates_per_lap": gates_total,
        "laps": round(laps, 2),
        "avg_speed_mps": round(float(np.mean(speeds)), 1) if speeds else 0.0,
        "crashed": crashed,
    }
    logger.info(
        "Saved %s | %dx%d | %d frames (%.2fs @ %.1ffps) | %.2f MB | gates=%d (%.2f laps) | avg=%.1f m/s | crashed=%s",
        stats["output"],
        final_w,
        final_h,
        stats["frames"],
        duration_s,
        effective_fps,
        size_mb,
        gates_passed,
        laps,
        stats["avg_speed_mps"],
        crashed,
    )
    return stats


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record headless simulator flight demo GIFs from trained PPO checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to SB3 PPO checkpoint (.zip).",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="circle",
        choices=TRACK_CHOICES,
        help="Simulator racing track.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="assets/sim/demo.gif",
        help="Output GIF file path.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Number of simulation steps to roll out.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=4,
        help="Render every Nth simulation step.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=0,
        help="Output GIF frame rate (0 = exact 1.0x real time from stride * control_dt).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=680,
        help="Target output GIF width in pixels (clamped to <=720).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic episode rollout.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device for policy inference and physics (cpu recommended).",
    )
    parser.add_argument(
        "--all-defaults",
        action="store_true",
        help="Batch-record all 4 default showcase tracks (circle, split_s, oval, figure8).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parse_args(raw_argv)

    if args.all_defaults:
        override_steps = "--steps" in raw_argv
        override_stride = "--stride" in raw_argv
        override_fps = "--fps" in raw_argv
        override_seed = "--seed" in raw_argv

        all_stats = []
        for spec in DEFAULT_SHOWCASE_SPECS:
            stats = record_demo(
                checkpoint=spec.checkpoint,
                track=spec.track,
                output=spec.output,
                steps=args.steps if override_steps else spec.steps,
                stride=args.stride if override_stride else spec.stride,
                fps=args.fps if override_fps else spec.fps,
                width=args.width,
                seed=args.seed if override_seed else spec.seed,
                device=args.device,
            )
            all_stats.append(stats)

        total_mb = sum(float(s["size_mb"]) for s in all_stats)
        logger.info("Recorded %d default showcase GIFs (total %.2f MB).", len(all_stats), total_mb)
        return 0

    if not args.checkpoint:
        logger.error("--checkpoint is required unless --all-defaults is specified.")
        return 2

    record_demo(
        checkpoint=args.checkpoint,
        track=args.track,
        output=args.output,
        steps=args.steps,
        stride=args.stride,
        fps=args.fps,
        width=args.width,
        seed=args.seed,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
