"""
Simple 3D renderer for drone racing simulation.

For debugging and visualization only - not for perception training.
Uses matplotlib for 3D view and OpenCV for POV camera view.
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .gates import Gate


@dataclass
class QuadrotorState:
    """Simple state container for renderer compatibility."""
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to rotation matrix."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q

    return np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [    2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z,     2*y*z - 2*x*w],
        [    2*x*z - 2*y*w,     2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])


class DroneRacingSimRenderer:
    """
    Matplotlib-based 3D renderer for drone racing simulation.

    Provides visualization of:
    - Drone position and orientation
    - Gate positions and pass-through direction
    - Trajectory history
    - Velocity vector
    - POV camera view (bottom middle)
    """

    def __init__(
        self,
        render_mode: str = "human",
        figsize: tuple[int, int] = (12, 10),
        history_length: int = 200,
        camera_fov: float = 70.0,
        camera_tilt: float = 30.0,
    ):
        """
        Initialize renderer.

        Args:
            render_mode: "human" for interactive, "rgb_array" for image output
            figsize: Figure size in inches
            history_length: Number of trajectory points to keep
            camera_fov: Camera field of view in degrees
            camera_tilt: Camera down-tilt angle in degrees
        """
        self.render_mode = render_mode
        self.figsize = figsize
        self.history_length = history_length
        self.camera_fov = camera_fov
        self.camera_fov_rad = np.radians(camera_fov)
        self.camera_tilt = camera_tilt
        self.camera_tilt_rad = np.radians(camera_tilt)

        self.fig = None
        self.ax_3d = None
        self.ax_pov = None
        self.trajectory_history: list[np.ndarray] = []

        self._initialized = False

    def _init_plot(self):
        """Initialize matplotlib figure and axes."""
        import matplotlib

        # Use Agg backend for rgb_array mode (headless, works in subprocesses)
        if self.render_mode == "rgb_array":
            matplotlib.use("Agg")

        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        import matplotlib.gridspec as gridspec

        if self.render_mode == "human":
            plt.ion()

        self.fig = plt.figure(figsize=self.figsize)

        # Create grid: 3D view on top (larger), POV view on bottom middle
        gs = gridspec.GridSpec(2, 3, height_ratios=[2, 1], hspace=0.25, wspace=0.3)

        # 3D view spans top row
        self.ax_3d = self.fig.add_subplot(gs[0, :], projection="3d")

        # POV view in bottom middle
        self.ax_pov = self.fig.add_subplot(gs[1, 1])

        # Keep reference for backward compatibility
        self.ax = self.ax_3d

        self._initialized = True

    def _draw_drone(self, state: QuadrotorState):
        """Draw drone as a cross with direction indicator."""
        pos = state.position
        R = quaternion_to_rotation_matrix(state.orientation)

        # Drone body (cross shape)
        arm_length = 0.3
        arms = np.array([
            [arm_length, 0, 0],
            [-arm_length, 0, 0],
            [0, arm_length, 0],
            [0, -arm_length, 0],
        ])

        # Transform arms to world frame
        for i, arm in enumerate(arms):
            end = pos + R @ arm
            color = "red" if i < 2 else "blue"
            self.ax_3d.plot(
                [pos[0], end[0]],
                [pos[1], end[1]],
                [pos[2], end[2]],
                color=color,
                linewidth=2,
            )

        # Camera direction indicator
        # Camera looks along +Z in camera frame = body X (forward) tilted by camera_tilt
        c, s = np.cos(self.camera_tilt_rad), np.sin(self.camera_tilt_rad)
        # Camera +Z in body frame: starts as body X, tilted up/down
        # With tilt, camera Z = [body_x tilted] = [c*body_x + s*body_z] (for pitch up = -tilt)
        cam_look_body = np.array([c, 0, -s])  # forward tilted up when tilt is negative
        cam_look_world = R @ cam_look_body
        forward = pos + cam_look_world * 0.5
        self.ax_3d.plot(
            [pos[0], forward[0]],
            [pos[1], forward[1]],
            [pos[2], forward[2]],
            color="green",
            linewidth=3,
        )

        # Drone center
        self.ax_3d.scatter(*pos, color="black", s=50, zorder=10)

        # Velocity vector
        vel = state.velocity
        if np.linalg.norm(vel) > 0.1:
            vel_normalized = vel / np.linalg.norm(vel) * 0.5
            end = pos + vel_normalized
            self.ax_3d.quiver(
                pos[0], pos[1], pos[2],
                vel_normalized[0], vel_normalized[1], vel_normalized[2],
                color="cyan", arrow_length_ratio=0.3, linewidth=1.5,
            )

    def _draw_gate(self, gate: Gate, is_current: bool = False):
        """Draw a racing gate."""
        corners = gate.get_corners_world()

        # Gate frame color
        color = "lime" if is_current else "orange"
        alpha = 1.0 if is_current else 0.6

        # Draw gate frame (rectangle)
        for i in range(4):
            j = (i + 1) % 4
            self.ax_3d.plot(
                [corners[i, 0], corners[j, 0]],
                [corners[i, 1], corners[j, 1]],
                [corners[i, 2], corners[j, 2]],
                color=color,
                linewidth=3 if is_current else 2,
                alpha=alpha,
            )

        # Gate center
        center = gate.position
        self.ax_3d.scatter(*center, color=color, s=30, alpha=alpha)

        # Forward direction (pass-through direction)
        forward = gate.get_forward_vector()
        end = center + forward * 0.5
        self.ax_3d.quiver(
            center[0], center[1], center[2],
            forward[0] * 0.5, forward[1] * 0.5, forward[2] * 0.5,
            color=color, arrow_length_ratio=0.3, alpha=alpha,
        )

    def _draw_trajectory(self):
        """Draw trajectory history."""
        if len(self.trajectory_history) < 2:
            return

        traj = np.array(self.trajectory_history)
        self.ax_3d.plot(
            traj[:, 0], traj[:, 1], traj[:, 2],
            color="purple", linewidth=1, alpha=0.5,
        )

    def _project_to_camera(
        self,
        point_world: np.ndarray,
        drone_pos: np.ndarray,
        drone_ori: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Project a world point to camera image coordinates.

        Returns:
            (x, y, depth) where x, y are in [-1, 1] normalized coords
        """
        R_drone = quaternion_to_rotation_matrix(drone_ori)

        # World to body frame
        delta = point_world - drone_pos
        body_frame = R_drone.T @ delta

        # Body frame: X=forward, Y=right, Z=up
        # Camera frame: X=right, Y=down, Z=forward (depth)
        # First permute body to camera base orientation
        cam_base = np.array([body_frame[1], -body_frame[2], body_frame[0]])

        # Then apply camera tilt (pitch around camera X-axis)
        # Negative tilt = look up = rotate Y toward Z
        c, s = np.cos(self.camera_tilt_rad), np.sin(self.camera_tilt_rad)
        cam_frame = np.array([
            cam_base[0],
            c * cam_base[1] - s * cam_base[2],
            s * cam_base[1] + c * cam_base[2]
        ])

        # Depth (Z in camera frame)
        depth = cam_frame[2]

        if depth <= 0.1:
            return 0.0, 0.0, -1.0  # Behind camera

        # Pinhole projection
        fx = fy = 1.0 / np.tan(self.camera_fov_rad / 2)
        x = fx * cam_frame[0] / depth
        y = fy * cam_frame[1] / depth

        return x, y, depth

    def _draw_pov(self, state: QuadrotorState, gate: Gate) -> np.ndarray:
        """
        Draw POV camera view using OpenCV.

        Returns:
            RGB image array of shape (pov_size, pov_size, 3)
        """
        # POV image size - matches matplotlib subplot dimensions approximately
        pov_size = 256

        # Create black image (BGR format for OpenCV)
        img = np.zeros((pov_size, pov_size, 3), dtype=np.uint8)

        def to_pixel(x: float, y: float) -> tuple[int, int]:
            """Convert normalized [-1, 1] coords to pixel coords."""
            px = int((x + 1) * pov_size / 2)
            py = int((1 - y) * pov_size / 2)  # Flip Y for image coords
            return (px, py)

        # Draw FOV boundary (gray rectangle)
        cv2.rectangle(img, to_pixel(-1, 1), to_pixel(1, -1), (128, 128, 128), 1)

        # Draw crosshair (dark gray)
        cv2.line(img, to_pixel(-1, 0), to_pixel(1, 0), (64, 64, 64), 1)
        cv2.line(img, to_pixel(0, -1), to_pixel(0, 1), (64, 64, 64), 1)

        # Project gate corners to camera
        corners_world = gate.get_corners_world()
        corners_2d = []
        all_visible = True

        for corner in corners_world:
            x, y, depth = self._project_to_camera(
                corner, state.position, state.orientation
            )
            if depth <= 0:
                all_visible = False
            corners_2d.append((x, y, depth))

        # Draw gate if at least partially visible
        if any(c[2] > 0 for c in corners_2d):
            # Draw gate edges
            for i in range(4):
                j = (i + 1) % 4
                x1, y1, d1 = corners_2d[i]
                x2, y2, d2 = corners_2d[j]

                if d1 > 0 and d2 > 0:
                    # BGR colors: lime=(0,255,0), yellow=(0,255,255)
                    color = (0, 255, 0) if all_visible else (0, 255, 255)
                    p1 = to_pixel(x1, y1)
                    p2 = to_pixel(x2, y2)
                    cv2.line(img, p1, p2, color, 2)

            # Draw corner points
            for i, (x, y, d) in enumerate(corners_2d):
                if d > 0:
                    in_fov = abs(x) <= 1.0 and abs(y) <= 1.0
                    # BGR colors: lime=(0,255,0), red=(0,0,255)
                    color = (0, 255, 0) if in_fov else (0, 0, 255)
                    pt = to_pixel(x, y)
                    cv2.circle(img, pt, 4, color, -1)
                    # Draw corner index
                    cv2.putText(
                        img, str(i), (pt[0] + 5, pt[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
                    )

        # Draw gate center projection (cyan cross)
        gate_x, gate_y, gate_d = self._project_to_camera(
            gate.position, state.position, state.orientation
        )
        if gate_d > 0:
            pt = to_pixel(gate_x, gate_y)
            # BGR cyan = (255, 255, 0)
            cv2.drawMarker(img, pt, (255, 255, 0), cv2.MARKER_CROSS, 10, 2)

        # Add text overlay with info
        speed = np.linalg.norm(state.velocity)
        dist = np.linalg.norm(gate.position - state.position)
        cv2.putText(
            img, f"Speed: {speed:.1f} m/s", (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
        )
        cv2.putText(
            img, f"Dist: {dist:.1f} m", (5, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
        )

        # Convert BGR to RGB for matplotlib display
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _draw_ground(self, bounds: tuple[float, float, float, float]):
        """Draw ground plane."""
        x_min, x_max, y_min, y_max = bounds
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 5),
            np.linspace(y_min, y_max, 5),
        )
        zz = np.zeros_like(xx)
        self.ax_3d.plot_surface(
            xx, yy, zz, alpha=0.1, color="gray"
        )

    def render(
        self,
        state: Optional[QuadrotorState],
        gates: list[Gate],
        current_gate_idx: int = 0,
    ) -> Optional[np.ndarray]:
        """
        Render the current state.

        Args:
            state: Current drone state
            gates: List of gates
            current_gate_idx: Index of current target gate

        Returns:
            RGB array if render_mode="rgb_array", None otherwise
        """
        import matplotlib.pyplot as plt

        if not self._initialized:
            self._init_plot()

        # Clear previous frame
        self.ax_3d.clear()

        # Update trajectory history
        if state is not None:
            self.trajectory_history.append(state.position.copy())
            if len(self.trajectory_history) > self.history_length:
                self.trajectory_history.pop(0)

        # Compute bounds from gates and drone
        all_positions = [g.position for g in gates]
        if state is not None:
            all_positions.append(state.position)

        if all_positions:
            positions = np.array(all_positions)
            margin = 5.0
            x_min, x_max = positions[:, 0].min() - margin, positions[:, 0].max() + margin
            y_min, y_max = positions[:, 1].min() - margin, positions[:, 1].max() + margin
            z_max = max(positions[:, 2].max() + margin, 5.0)

            # Draw ground
            self._draw_ground((x_min, x_max, y_min, y_max))

            # Set axis limits
            self.ax_3d.set_xlim(x_min, x_max)
            self.ax_3d.set_ylim(y_min, y_max)
            self.ax_3d.set_zlim(0, z_max)

        # Draw gates
        for i, gate in enumerate(gates):
            self._draw_gate(gate, is_current=(i == current_gate_idx))

        # Draw drone
        if state is not None:
            self._draw_drone(state)

        # Draw trajectory
        self._draw_trajectory()

        # Labels for 3D view
        self.ax_3d.set_xlabel("X [m]")
        self.ax_3d.set_ylabel("Y [m]")
        self.ax_3d.set_zlabel("Z [m]")
        self.ax_3d.set_title("Drone Racing Simulation")

        # Equal aspect ratio
        self.ax_3d.set_box_aspect([1, 1, 0.5])

        # Draw POV camera view using OpenCV
        if state is not None and gates and current_gate_idx < len(gates):
            current_gate = gates[current_gate_idx]
            pov_img = self._draw_pov(state, current_gate)
            # Display in matplotlib axis
            self.ax_pov.clear()
            self.ax_pov.imshow(pov_img)
            self.ax_pov.set_title(
                f"POV Camera (FOV={self.camera_fov}°, tilt={self.camera_tilt}°)",
                fontsize=9
            )
            self.ax_pov.axis("off")

        if self.render_mode == "human":
            plt.pause(0.001)
            return None
        elif self.render_mode == "rgb_array":
            # Render to RGB array
            self.fig.canvas.draw()
            # Use buffer_rgba() for compatibility with newer matplotlib
            buf = self.fig.canvas.buffer_rgba()
            data = np.asarray(buf, dtype=np.uint8)
            data = data.reshape(self.fig.canvas.get_width_height()[::-1] + (4,))
            # Convert RGBA to RGB
            return data[:, :, :3].copy()

        return None

    def close(self):
        """Clean up matplotlib resources."""
        import matplotlib.pyplot as plt

        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
            self.ax_3d = None
            self.ax_pov = None
        self._initialized = False
        self.trajectory_history = []
