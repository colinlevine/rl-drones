#!/usr/bin/env python3
"""Live perception debug viewer.

Shows real-time perception model output overlaid on DCL game capture.
Run alongside training to verify gate detection is working.

Usage:
    python scripts/live_perception.py
    python scripts/live_perception.py --threshold 0.5  # corner confidence threshold
"""

import argparse
import time

import cv2
import numpy as np
import torch
from PIL import Image

from drone_racing.rl.obs_builders_v2 import (
    PerceptionObsBuilderV2,
    _find_dcl_window,
    _capture_x11_window,
    IMAGE_SIZE_V2,
)


def main():
    parser = argparse.ArgumentParser(description="Live perception debug viewer")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model_v2.pt",
        help="Path to perception model checkpoint",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Corner confidence threshold for display",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Target display FPS",
    )
    args = parser.parse_args()

    # Find DCL window
    window = _find_dcl_window()
    if window is None:
        print("ERROR: DCL window not found. Make sure the game is running.")
        return 1

    window_id = int(window["id"], 16)
    print(f"Found DCL window: {window['width']}x{window['height']}")

    # Load perception model
    print(f"Loading perception model from {args.checkpoint}...")
    from drone_racing.models.perception_v2 import PerceptionModelV2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PerceptionModelV2(pretrained=False, image_size=IMAGE_SIZE_V2)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    model.to(device)
    print(f"Model loaded on {device}")

    # Precompute normalization
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # Colors for corners (BGR for cv2)
    corner_colors = [
        (0, 255, 0),    # green - top-left
        (0, 255, 255),  # yellow - top-right
        (0, 0, 255),    # red - bottom-right
        (255, 0, 0),    # blue - bottom-left
    ]
    corner_names = ["TL", "TR", "BR", "BL"]

    print("\nLive perception viewer started. Press 'q' to quit.\n")
    print("Corner colors: TL=green, TR=yellow, BR=red, BL=blue")
    print("-" * 50)

    frame_time = 1.0 / args.fps

    # Create resizable window at smaller size
    cv2.namedWindow("DCL Perception Debug", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("DCL Perception Debug", 640, 400)

    try:
        while True:
            start = time.time()

            # Capture frame
            frame = _capture_x11_window(window_id)
            if frame is None:
                print("Capture failed, retrying...")
                time.sleep(0.5)
                continue

            h, w = frame.shape[:2]

            # Preprocess for model
            img = Image.fromarray(frame)
            img = img.resize((IMAGE_SIZE_V2, IMAGE_SIZE_V2), Image.BILINEAR)
            tensor = torch.from_numpy(np.array(img)).float() / 255.0
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)
            tensor = (tensor - mean) / std

            # Run inference
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(tensor)

            # Extract outputs
            pose = outputs["pose"].squeeze(0).float().cpu().numpy()
            corners = outputs["corners"].squeeze(0).float().cpu().numpy()  # [4, 2] in [0, 1]
            corner_conf = outputs["corner_conf"].squeeze(0).float().cpu().numpy()  # [4]
            covariance = outputs["covariance"].squeeze(0).float().cpu().numpy()  # [6]

            # Draw on frame
            display = frame.copy()

            # Draw corners
            for i, (corner, conf) in enumerate(zip(corners, corner_conf)):
                # Convert [0,1] to pixel coords
                cx = int(corner[0] * w)
                cy = int(corner[1] * h)

                color = corner_colors[i]

                if conf >= args.threshold:
                    # Confident - solid circle
                    cv2.circle(display, (cx, cy), 12, color, -1)
                    cv2.circle(display, (cx, cy), 12, (255, 255, 255), 2)
                else:
                    # Low confidence - hollow circle
                    cv2.circle(display, (cx, cy), 12, color, 2)

                # Label with confidence
                label = f"{corner_names[i]}:{conf:.2f}"
                cv2.putText(display, label, (cx + 15, cy + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw gate outline if all corners confident
            if all(c >= args.threshold for c in corner_conf):
                pts = [(int(corners[i][0] * w), int(corners[i][1] * h)) for i in range(4)]
                for i in range(4):
                    cv2.line(display, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)

            # Pose info overlay
            tx, ty, tz, rx, ry, rz = pose
            pose_text = [
                f"Pose: tx={tx:.2f} ty={ty:.2f} tz={tz:.2f}",
                f"      rx={rx:.2f} ry={ry:.2f} rz={rz:.2f}",
                f"Conf: {corner_conf.mean():.2f} (min={corner_conf.min():.2f})",
                f"Cov:  {covariance.mean():.3f}",
            ]

            y_offset = 30
            for text in pose_text:
                cv2.putText(display, text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_offset += 25

            # Screen brightness (for dark detection debug)
            brightness = frame.mean()
            cv2.putText(display, f"Brightness: {brightness:.1f}", (10, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Show
            cv2.imshow("DCL Perception Debug", cv2.cvtColor(display, cv2.COLOR_RGB2BGR))

            # Handle quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            # Frame rate limiting
            elapsed = time.time() - start
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    exit(main())
