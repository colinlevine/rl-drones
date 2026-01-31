"""SOTA Reward function for V2 drone racing RL.

Designed to beat MonoRace baseline with 4 key components:
1. Boundary-Aware Hinge Perception Penalty - Penalize corners near screen edges
2. Potential-Based Progress Reward - Reward velocity/momentum toward next gate
3. Hardware Smoothness Penalty - Penalize high-frequency oscillations for ESC safety
4. Performance-Driven Curriculum - Adaptive gate scaling and velocity limits

References:
- Hinge loss for boundary-awareness: Prevents PnP estimation failures at screen edges
- Potential-based shaping: Ng, Harada, Russell (1999) - guarantees policy invariance
- Action smoothness: Essential for real-world ESC/motor protection
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# V2 Observation indices (150D hybrid state layout)
POSE_START = 0
POSE_END = 6  # tx, ty, tz, rx, ry, rz
COVARIANCE_START = 6
COVARIANCE_END = 12  # pose uncertainty
CORNER_CONF_START = 12
CORNER_CONF_END = 16  # per-corner confidence
VELOCITY_START = 16
VELOCITY_END = 22  # vx, vy, vz, wx, wy, wz
LATENT_START = 22
LATENT_END = 150  # 128D context


class RacingRewardV2:
    """SOTA reward function for beating MonoRace.

    Components:
        1. Hinge Perception Penalty: Exponential penalty when corners near edges
        2. Potential-Based Progress: delta-phi reward for momentum toward gate
        3. Hardware Smoothness: ||a_t - a_{t-1}||^2 penalty
        4. Gate Pass Reward: Sparse reward on successful traversal
        5. Crash Penalty: Large negative on crash

    The curriculum system provides 4 stages:
        Stage 1 (Discovery): 10 m/s, hinge=0.75 - learn to look at gates
        Stage 2 (Refinement): 15 m/s, hinge=0.85 - moderate banking
        Stage 3 (High Speed): 20 m/s, hinge=0.90 - near race pace
        Stage 4 (Superhuman): No cap, hinge=0.95 - full send

    Attributes:
        hinge_threshold: Maximum corner coordinate before penalty kicks in
        hinge_lambda: Scaling factor for hinge penalty
        hinge_k: Exponential steepness for hinge penalty
        progress_scale: Scaling for potential-based progress reward
        smooth_lambda: Scaling for action smoothness penalty
        gate_reward: Sparse reward for gate traversal
        crash_penalty: Large negative for crash
        velocity_max: Curriculum velocity limit (None = disabled)
        curriculum_stage: Current curriculum stage (1-4)
    """

    def __init__(
        self,
        # Hinge penalty params
        hinge_threshold: float = 0.75,
        hinge_lambda: float = 2.0,
        hinge_k: float = 5.0,
        # Progress reward params
        progress_scale: float = 1.0,
        # Smoothness penalty params
        smooth_lambda: float = 0.1,
        # Sparse rewards
        gate_reward: float = 20.0,
        crash_penalty: float = -100.0,
        # Curriculum params (updated externally)
        velocity_max: float | None = 10.0,
        # Gate pass detection thresholds
        gate_pass_z_threshold: float = 0.5,
        gate_pass_xy_threshold: float = 0.3,
    ):
        """Initialize V2 reward function.

        Args:
            hinge_threshold: d_max threshold in image coords [-1, 1]
            hinge_lambda: Hinge penalty scaling factor
            hinge_k: Exponential steepness for hinge penalty
            progress_scale: Potential difference scaling
            smooth_lambda: Smoothness penalty scaling
            gate_reward: Sparse reward for gate traversal
            crash_penalty: Penalty for crash
            velocity_max: Max velocity for curriculum (m/s), None to disable
            gate_pass_z_threshold: Forward distance threshold for gate pass detection
            gate_pass_xy_threshold: Lateral threshold for gate pass detection
        """
        # Hinge penalty params
        self.hinge_threshold = hinge_threshold
        self.hinge_lambda = hinge_lambda
        self.hinge_k = hinge_k

        # Progress reward params
        self.progress_scale = progress_scale

        # Smoothness penalty params
        self.smooth_lambda = smooth_lambda

        # Sparse rewards
        self.gate_reward = gate_reward
        self.crash_penalty = crash_penalty

        # Curriculum params
        self.velocity_max = velocity_max
        self.curriculum_stage: int = 1

        # Gate pass detection
        self.gate_pass_z_threshold = gate_pass_z_threshold
        self.gate_pass_xy_threshold = gate_pass_xy_threshold

        # Internal state (reset on episode boundary)
        self._prev_action: NDArray[np.float32] | None = None
        self._prev_potential: float = 0.0
        self._prev_pose: NDArray[np.float32] | None = None
        self._gate_was_close: bool = False

        logger.info(
            f"RacingRewardV2 initialized: hinge_threshold={hinge_threshold}, "
            f"progress_scale={progress_scale}, smooth_lambda={smooth_lambda}"
        )

    def reset(self) -> None:
        """Reset internal state on episode boundary.

        CRITICAL: Must reset _prev_potential to avoid fake reward spike
        when transitioning from end of high-speed lap to start of new one.
        """
        self._prev_action = None
        self._prev_potential = 0.0
        self._prev_pose = None
        self._gate_was_close = False
        logger.debug("RacingRewardV2 reset")

    def _compute_hinge_penalty(
        self, corners: NDArray[np.float32] | None
    ) -> float:
        """Boundary-aware hinge penalty on corner positions.

        Applies exponential penalty when any corner is near the screen edge,
        which indicates risk of PnP estimation failure.

        Args:
            corners: [4, 2] corner coords in [-1, 1], or None

        Returns:
            Penalty (negative or zero)
        """
        if corners is None:
            return 0.0

        # d_max = max absolute coordinate across all corners
        d_max = float(np.abs(corners).max())

        # Free zone: no penalty if all corners well within frame
        if d_max < self.hinge_threshold:
            return 0.0

        # Clamp d_max to prevent exp overflow (max penalty at d_max = 2.0)
        d_max = min(d_max, 2.0)

        # Exponential penalty for corners near edge
        # penalty = -lambda * exp(k * (d_max - threshold))
        penalty = -self.hinge_lambda * np.exp(
            self.hinge_k * (d_max - self.hinge_threshold)
        )
        return float(penalty)

    def _compute_potential(self, pose: NDArray[np.float32]) -> float:
        """Compute potential phi(s) based on progress toward gate.

        Uses negative distance to gate center as potential.
        phi(s) = -||position - gate_center||

        In the V2 system, EPro-PnP outputs pose relative to the gate,
        so tz (pose[2]) is the forward distance to the gate.
        Negative tz means gate is in front of the drone.

        Args:
            pose: [6] tx, ty, tz, rx, ry, rz

        Returns:
            Potential value (higher = closer to gate)
        """
        # tz is forward distance - use as primary progress metric
        # Negative tz means gate is in front, so potential = -tz
        # As we approach gate (tz decreases toward 0), potential increases
        potential = -pose[2]
        return float(potential)

    def _compute_progress_reward(self, pose: NDArray[np.float32]) -> float:
        """Potential-based reward: r = phi(s_t) - phi(s_{t-1}).

        This reward shaping is theoretically guaranteed to not change
        the optimal policy (Ng, Harada, Russell 1999).

        Args:
            pose: Current pose [6]

        Returns:
            Progress reward (positive when approaching gate)
        """
        current_potential = self._compute_potential(pose)
        reward = (current_potential - self._prev_potential) * self.progress_scale
        self._prev_potential = current_potential
        return float(reward)

    def _compute_smoothness_penalty(
        self, action: NDArray[np.float32]
    ) -> float:
        """Penalize high-frequency control oscillations.

        Uses squared L2 norm of action difference:
        r = -lambda_smooth * ||a_t - a_{t-1}||^2

        Squared penalty penalizes small "shivers" appropriately while
        not over-penalizing large tactical maneuvers.

        Args:
            action: Current action [4]

        Returns:
            Smoothness penalty (negative or zero)
        """
        if self._prev_action is None:
            return 0.0

        delta = action - self._prev_action
        penalty = -self.smooth_lambda * float(np.sum(delta**2))
        return penalty

    def _compute_velocity_penalty(
        self, obs: NDArray[np.float32]
    ) -> float:
        """Soft penalty for exceeding velocity_max.

        Disabled when velocity_max is None (stage 4 only).

        Args:
            obs: 150D hybrid state vector

        Returns:
            Penalty (negative or zero)
        """
        if self.velocity_max is None:
            return 0.0

        # V2 obs: velocity at indices 16:19 (vx, vy, vz)
        velocity = obs[VELOCITY_START:VELOCITY_START + 3]
        speed = float(np.linalg.norm(velocity))

        if speed > self.velocity_max:
            excess = speed - self.velocity_max
            return -0.5 * excess  # Linear penalty
        return 0.0

    def _detect_gate_pass(self, pose: NDArray[np.float32]) -> bool:
        """Detect if drone has passed through a gate.

        Gate pass is detected when:
        1. Gate was previously close (small |tz|)
        2. tz crosses from negative to positive (passed through gate)

        Args:
            pose: Current pose [6] (tx, ty, tz, rx, ry, rz)

        Returns:
            True if gate pass detected
        """
        if self._prev_pose is None:
            return False

        tx, ty, tz = pose[0], pose[1], pose[2]
        prev_tz = self._prev_pose[2]

        # Check if drone is roughly aligned with gate (small lateral offset)
        is_aligned = abs(tx) < self.gate_pass_xy_threshold and abs(ty) < self.gate_pass_xy_threshold

        # Check if gate was close in previous frame
        was_close = abs(prev_tz) < self.gate_pass_z_threshold

        # Check if tz crossed from negative to positive (passed through)
        crossed_gate = prev_tz < 0 and tz >= 0

        gate_passed = is_aligned and was_close and crossed_gate

        if gate_passed:
            logger.info(
                f"Gate pass detected: prev_tz={prev_tz:.3f}, tz={tz:.3f}, "
                f"tx={tx:.3f}, ty={ty:.3f}"
            )

        return gate_passed

    def compute(
        self,
        obs: NDArray[np.float32],
        action: NDArray[np.float32],
        corners: NDArray[np.float32] | None = None,
        is_crashed: bool = False,
    ) -> tuple[float, dict[str, float]]:
        """Compute total reward with all components.

        Args:
            obs: 150D hybrid state vector
            action: 4D action taken
            corners: [4, 2] corner positions from obs_builder cache ([-1, 1])
            is_crashed: Whether crash was detected

        Returns:
            Tuple of (total_reward, info_dict with component breakdown)
        """
        # Extract pose from hybrid state
        pose = obs[POSE_START:POSE_END].copy()

        components: dict[str, float] = {}
        total = 0.0

        # 1. Crash penalty
        if is_crashed:
            components["crash"] = self.crash_penalty
            total += self.crash_penalty
        else:
            components["crash"] = 0.0

        # 2. Gate pass reward
        if self._detect_gate_pass(pose):
            components["gate"] = self.gate_reward
            total += self.gate_reward
        else:
            components["gate"] = 0.0

        # 3. Hinge perception penalty
        hinge = self._compute_hinge_penalty(corners)
        components["hinge"] = hinge
        total += hinge

        # 4. Progress reward (potential-based)
        progress = self._compute_progress_reward(pose)
        components["progress"] = progress
        total += progress

        # 5. Smoothness penalty
        smooth = self._compute_smoothness_penalty(action)
        components["smooth"] = smooth
        total += smooth

        # 6. Velocity penalty (curriculum-based)
        velocity = self._compute_velocity_penalty(obs)
        components["velocity"] = velocity
        total += velocity

        # Update internal state for next step
        self._prev_action = action.copy()
        self._prev_pose = pose.copy()

        # Clamp total reward to prevent overflow in SB3 buffers
        total = float(np.clip(total, -1000.0, 1000.0))

        components["total"] = total
        return total, components

    def get_reward_weights(self) -> dict[str, float]:
        """Get current reward weights for logging/tuning.

        Returns:
            Dict of reward component weights.
        """
        return {
            "hinge_threshold": self.hinge_threshold,
            "hinge_lambda": self.hinge_lambda,
            "hinge_k": self.hinge_k,
            "progress_scale": self.progress_scale,
            "smooth_lambda": self.smooth_lambda,
            "gate_reward": self.gate_reward,
            "crash_penalty": self.crash_penalty,
            "velocity_max": self.velocity_max,
            "curriculum_stage": self.curriculum_stage,
        }

    def set_curriculum_params(
        self,
        velocity_max: float | None = ...,  # Use ... as sentinel (None is valid value)
        hinge_threshold: float | None = None,
    ) -> None:
        """Update curriculum parameters.

        Args:
            velocity_max: New velocity limit (m/s), or None to disable penalty
            hinge_threshold: New hinge threshold
        """
        if velocity_max is not ...:
            self.velocity_max = velocity_max
        if hinge_threshold is not None:
            self.hinge_threshold = hinge_threshold

        logger.info(
            f"Curriculum updated: velocity_max={self.velocity_max}, "
            f"hinge_threshold={self.hinge_threshold}"
        )
