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

import cv2
import matplotlib

matplotlib.use("Agg")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rl_drones.rl.custom_policy import load_ppo_checkpoint
from rl_drones.sim import DroneRacingSimEnv
from rl_drones.sim.gates import Gate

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


# Exact 1.0x real-time defaults: control_dt=0.02s, stride=2 -> 40ms/frame (25.0 fps).
# GIF frame delays are quantized to 10ms centiseconds, so 40ms is exact 1.00x real time.
DEFAULT_SHOWCASE_SPECS: tuple[DemoSpec, ...] = (
    DemoSpec(
        track="circle",
        checkpoint="checkpoints/sim_rl/multi_track/circle/ppo_sim_best.zip",
        output="assets/sim/circle.gif",
        steps=280,
        stride=2,
        fps=0,
        seed=42,
    ),
    DemoSpec(
        track="split_s",
        checkpoint="checkpoints/sim_rl/multi_track/split_s/ppo_sim_best.zip",
        output="assets/sim/split_s.gif",
        steps=260,
        stride=2,
        fps=0,
        seed=42,
    ),
    DemoSpec(
        track="oval",
        checkpoint="checkpoints/sim_rl/multi_track/oval/ppo_sim_best.zip",
        output="assets/sim/oval.gif",
        steps=260,
        stride=2,
        fps=0,
        seed=42,
    ),
    DemoSpec(
        track="figure8",
        checkpoint="checkpoints/sim_rl/multi_track/figure8/ppo_sim_best.zip",
        output="assets/sim/figure8.gif",
        steps=300,
        stride=2,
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


def _clip_and_project_segment(
    p0_cam: np.ndarray,
    p1_cam: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    z_near: float = 0.25,
) -> Optional[tuple[tuple[int, int], tuple[int, int]]]:
    """Clip a 3D camera-frame segment against z >= z_near and project to pixel coords."""
    z0, z1 = float(p0_cam[2]), float(p1_cam[2])
    if z0 < z_near and z1 < z_near:
        return None
    a = p0_cam.copy()
    b = p1_cam.copy()
    if z0 < z_near:
        t = (z_near - z0) / max(1e-6, z1 - z0)
        a = a + t * (b - a)
    elif z1 < z_near:
        t = (z_near - z1) / max(1e-6, z0 - z1)
        b = b + t * (a - b)

    u0 = int(round(cx + fx * a[0] / a[2]))
    v0 = int(round(cy + fy * a[1] / a[2]))
    u1 = int(round(cx + fx * b[0] / b[2]))
    v1 = int(round(cy + fy * b[1] / b[2]))

    # Reject wildly off-screen segments to prevent OpenCV overflow
    lim = 4096
    if max(abs(u0), abs(v0), abs(u1), abs(v1)) > lim:
        # Clamp via Liang-Barsky style segment clipping to viewport margin
        p0f = np.array([float(u0), float(v0)])
        p1f = np.array([float(u1), float(v1)])
        d = p1f - p0f
        t0, t1 = 0.0, 1.0
        for p_val, q_val in (
            (-d[0], p0f[0] + lim),
            (d[0], lim - p0f[0]),
            (-d[1], p0f[1] + lim),
            (d[1], lim - p0f[1]),
        ):
            if abs(p_val) < 1e-6:
                if q_val < 0:
                    return None
            else:
                r = q_val / p_val
                if p_val < 0:
                    t0 = max(t0, r)
                else:
                    t1 = min(t1, r)
        if t0 > t1:
            return None
        q0 = p0f + t0 * d
        q1 = p0f + t1 * d
        u0, v0 = int(round(q0[0])), int(round(q0[1]))
        u1, v1 = int(round(q1[0])), int(round(q1[1]))

    return (u0, v0), (u1, v1)


def _render_chase_pov(
    drone_pos: np.ndarray,
    cam_fwd: np.ndarray,
    gates: list[Gate],
    current_gate_idx: int,
    speed_mps: float,
    size: int = 320,
    fov_deg: float = 105.0,
) -> Image.Image:
    """Render an upright, velocity-aligned FPV chase-cam with sky, horizon, ground grid, and all gates."""
    h = size
    w = size
    cx, cy = w / 2.0, h / 2.0
    fx = fy = (w / 2.0) / np.tan(np.radians(fov_deg) / 2.0)

    # Right-handed upright camera basis: +X=right, +Y=down, +Z=forward
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = cam_fwd.astype(np.float64)
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, world_up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= r_norm
    up = np.cross(right, fwd)
    down = -up

    # Camera rotation matrix: world delta -> camera [right, down, forward]
    R_w2c = np.vstack([right, down, fwd])

    def to_cam(pt_world: np.ndarray) -> np.ndarray:
        return R_w2c @ (pt_world - drone_pos)

    # Horizon row in pixels (pitch = arcsin(fwd_z))
    pitch = float(np.arcsin(np.clip(fwd[2], -0.95, 0.95)))
    v_horizon = int(round(cy + fy * np.tan(pitch)))

    # Sky & ground background (BGR for OpenCV)
    img = np.empty((h, w, 3), dtype=np.uint8)
    h_clamped = int(np.clip(v_horizon, 0, h))
    if h_clamped > 0:
        # Subtle vertical sky gradient (deep slate -> horizon blue-gray)
        t = np.linspace(0.0, 1.0, h_clamped, dtype=np.float32)[:, None]
        sky_top = np.array([48, 30, 20], dtype=np.float32)      # BGR
        sky_bot = np.array([92, 66, 48], dtype=np.float32)      # BGR
        sky_grad = (sky_top * (1.0 - t) + sky_bot * t).astype(np.uint8)
        img[:h_clamped, :] = sky_grad[:, None, :]
    if h_clamped < h:
        # Ground plane with subtle depth darkening
        t = np.linspace(0.0, 1.0, h - h_clamped, dtype=np.float32)[:, None]
        gnd_far = np.array([44, 38, 34], dtype=np.float32)      # BGR
        gnd_near = np.array([28, 24, 22], dtype=np.float32)     # BGR
        gnd_grad = (gnd_far * (1.0 - t) + gnd_near * t).astype(np.uint8)
        img[h_clamped:, :] = gnd_grad[:, None, :]

    # Draw 3D perspective ground grid at z = 0 around drone
    grid_step = 4.0
    grid_radius = 44.0
    gx0 = np.floor((drone_pos[0] - grid_radius) / grid_step) * grid_step
    gx1 = np.ceil((drone_pos[0] + grid_radius) / grid_step) * grid_step
    gy0 = np.floor((drone_pos[1] - grid_radius) / grid_step) * grid_step
    gy1 = np.ceil((drone_pos[1] + grid_radius) / grid_step) * grid_step

    grid_color = (64, 56, 50)  # subtle muted BGR
    for x in np.arange(gx0, gx1 + 0.1, grid_step):
        seg = _clip_and_project_segment(
            to_cam(np.array([x, gy0, 0.0])),
            to_cam(np.array([x, gy1, 0.0])),
            fx, fy, cx, cy,
        )
        if seg is not None:
            cv2.line(img, seg[0], seg[1], grid_color, 1, cv2.LINE_AA)
    for y in np.arange(gy0, gy1 + 0.1, grid_step):
        seg = _clip_and_project_segment(
            to_cam(np.array([gx0, y, 0.0])),
            to_cam(np.array([gx1, y, 0.0])),
            fx, fy, cx, cy,
        )
        if seg is not None:
            cv2.line(img, seg[0], seg[1], grid_color, 1, cv2.LINE_AA)

    # Horizon line
    if 0 <= v_horizon < h:
        cv2.line(img, (0, v_horizon), (w - 1, v_horizon), (125, 98, 76), 1, cv2.LINE_AA)

    # Subtle track path guide connecting consecutive gate centers
    n_gates = len(gates)
    if n_gates >= 2:
        for i in range(n_gates):
            p_a = gates[i].position.astype(np.float64)
            p_b = gates[(i + 1) % n_gates].position.astype(np.float64)
            seg = _clip_and_project_segment(to_cam(p_a), to_cam(p_b), fx, fy, cx, cy)
            if seg is not None:
                is_next_leg = (i == current_gate_idx)
                col = (140, 115, 70) if is_next_leg else (82, 70, 58)
                cv2.line(img, seg[0], seg[1], col, 1, cv2.LINE_AA)

    # Draw all gates sorted farthest -> nearest (painter's algorithm)
    gate_order = sorted(
        range(n_gates),
        key=lambda idx: float(np.linalg.norm(gates[idx].position - drone_pos)),
        reverse=True,
    )

    for idx in gate_order:
        gate = gates[idx]
        is_current = (idx == current_gate_idx)
        corners_w = gate.get_corners_world().astype(np.float64)  # [4, 3]: TL, TR, BR, BL
        corners_c = [to_cam(c) for c in corners_w]
        if all(c[2] < 0.25 for c in corners_c):
            continue

        # Support legs from bottom corners (BR=2, BL=3) down to ground z=0 for height perception
        post_color = (70, 145, 95) if is_current else (68, 92, 130)
        for bi in (2, 3):
            bot_w = corners_w[bi]
            gnd_w = np.array([bot_w[0], bot_w[1], 0.0], dtype=np.float64)
            seg = _clip_and_project_segment(to_cam(bot_w), to_cam(gnd_w), fx, fy, cx, cy)
            if seg is not None:
                cv2.line(img, seg[0], seg[1], post_color, 2 if is_current else 1, cv2.LINE_AA)

        # Gate frame edges (BGR: bright emerald/lime for target, warm orange for others)
        frame_color = (153, 211, 52) if is_current else (60, 146, 251)
        thickness = 3 if is_current else 2
        for e in range(4):
            seg = _clip_and_project_segment(corners_c[e], corners_c[(e + 1) % 4], fx, fy, cx, cy)
            if seg is not None:
                cv2.line(img, seg[0], seg[1], frame_color, thickness, cv2.LINE_AA)

        # Target gate center marker
        if is_current:
            center_c = to_cam(gate.position.astype(np.float64))
            if center_c[2] > 0.25:
                u = int(round(cx + fx * center_c[0] / center_c[2]))
                v = int(round(cy + fy * center_c[1] / center_c[2]))
                if 0 <= u < w and 0 <= v < h:
                    cv2.drawMarker(img, (u, v), (248, 189, 56), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

    # Subtle center reticle
    ret_col = (180, 190, 200)
    icx, icy = int(cx), int(cy)
    cv2.line(img, (icx - 8, icy), (icx - 3, icy), ret_col, 1, cv2.LINE_AA)
    cv2.line(img, (icx + 3, icy), (icx + 8, icy), ret_col, 1, cv2.LINE_AA)
    cv2.line(img, (icx, icy - 8), (icx, icy - 3), ret_col, 1, cv2.LINE_AA)
    cv2.line(img, (icx, icy + 3), (icx, icy + 8), ret_col, 1, cv2.LINE_AA)

    # Minimal clean HUD readout (top-left of POV panel)
    dist = float(np.linalg.norm(gates[current_gate_idx].position - drone_pos)) if gates else 0.0
    alt = float(drone_pos[2])
    cv2.putText(
        img, f"ALT {alt:4.1f}m  DIST {dist:4.1f}m", (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA,
    )

    # Convert BGR -> RGB and add crisp subtitle header
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pov_pil = Image.fromarray(rgb)
    title_h = 22
    panel = Image.new("RGB", (w, h + title_h), (255, 255, 255))
    panel.paste(pov_pil, (0, title_h))
    pdraw = ImageDraw.Draw(panel)
    pfont = _load_font(size=12, bold=False, mono=False)
    pdraw.text((w // 2, title_h // 2), "Chase-Cam FPV (Stabilized)", fill=(30, 41, 59), font=pfont, anchor="mm")
    return panel


def _compose_frame(
    raw_frame: np.ndarray,
    pov_panel: Optional[Image.Image],
    telemetry: FrameTelemetry,
    track: str,
    box_3d: tuple[int, int, int, int],
    target_width: int,
) -> Image.Image:
    """Crop 3D panel, pair with stabilized chase-cam POV, add dark header banner, and resize."""
    x0, y0, x1, y1 = box_3d
    panel_3d = Image.fromarray(raw_frame[y0:y1, x0:x1])

    if pov_panel is not None:
        # Scale POV panel cleanly so it is crisp and balanced next to the 3D plot
        desired_pov_h = int(round(panel_3d.height * 0.86))
        pov_scale = desired_pov_h / max(1, pov_panel.height)
        pov_w = max(1, int(round(pov_panel.width * pov_scale)))
        pov_h = max(1, int(round(pov_panel.height * pov_scale)))
        panel_pov = pov_panel.resize((pov_w, pov_h), Image.Resampling.LANCZOS)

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
    pov_panels: list[Image.Image] = []
    telemetries: list[FrameTelemetry] = []

    obs, _ = env.reset()
    obs = obs[0]
    gates_total = len(env.gates)
    gates_passed = 0
    crashed = False
    speeds: list[float] = []

    # Initialize smoothed velocity-aligned chase-cam direction toward first gate
    init_pos = env.dynamics.position[0].detach().cpu().numpy().astype(np.float64)
    init_to_gate = env.gates[0].position.astype(np.float64) - init_pos
    cam_fwd = init_to_gate / max(1e-8, float(np.linalg.norm(init_to_gate)))

    try:
        for step in range(1, steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action[np.newaxis, :])
            obs = obs[0]

            pos = env.dynamics.position[0].detach().cpu().numpy().astype(np.float64)
            vel = env.dynamics.velocity[0].detach().cpu().numpy().astype(np.float64)
            speed = float(np.linalg.norm(vel))
            speeds.append(speed)

            if bool(terminated[0]):
                crashed = True
                logger.warning("Drone terminated early on track=%s at step %d!", track, step)
                break

            gates_passed = int(info["gates_passed"][0])
            cur_gate_idx = int(env.gate_system.current_gate_idx[0].item())

            # Update smoothed upright flight-direction camera (velocity + gentle gate look-ahead)
            to_gate = env.gates[cur_gate_idx].position.astype(np.float64) - pos
            to_gate_norm = float(np.linalg.norm(to_gate))
            to_gate_hat = to_gate / max(1e-8, to_gate_norm)
            if speed > 1.5:
                vel_hat = vel / speed
                target_dir = 0.80 * vel_hat + 0.20 * to_gate_hat
            else:
                target_dir = to_gate_hat
            target_dir /= max(1e-8, float(np.linalg.norm(target_dir)))
            # Clamp vertical pitch to +/-35 deg so horizon stays readable on steep dives/climbs
            max_sin = float(np.sin(np.radians(35.0)))
            if abs(target_dir[2]) > max_sin:
                horiz_scale = np.sqrt(max(1e-6, 1.0 - max_sin * max_sin)) / max(1e-6, float(np.linalg.norm(target_dir[:2])))
                target_dir = np.array([target_dir[0] * horiz_scale, target_dir[1] * horiz_scale, np.sign(target_dir[2]) * max_sin])
            cam_fwd = 0.78 * cam_fwd + 0.22 * target_dir
            cam_fwd /= max(1e-8, float(np.linalg.norm(cam_fwd)))

            if step == 1 or step % stride == 0:
                frame = env.render_monitor()
                if frame is not None:
                    raw_frames.append(frame)
                    pov_panels.append(
                        _render_chase_pov(
                            drone_pos=pos,
                            cam_fwd=cam_fwd,
                            gates=env.gates,
                            current_gate_idx=cur_gate_idx,
                            speed_mps=speed,
                        )
                    )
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

    box_3d, _ = _compute_panel_crops(raw_frames)
    composed_frames = [
        _compose_frame(frame, pov_panel, tel, track, box_3d, target_width=width)
        for frame, pov_panel, tel in zip(raw_frames, pov_panels, telemetries)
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
        default=2,
        help="Render every Nth simulation step (2 = 25 fps at exact 1x real time).",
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
