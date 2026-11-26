"""
MonoRace-style drone racing simulator.

GPU-accelerated physics for high-throughput RL training.
"""

from .dynamics import (
    QuadrotorDynamicsTorch as QuadrotorDynamics,
    QuadrotorParamsTorch as QuadrotorParams,
    quaternion_multiply_batch,
    quaternion_to_rotation_matrix_batch,
    quaternion_to_euler_batch,
    euler_to_quaternion_batch,
)
from .gates import GateSystemTorch as GateSystem, Gate
from .env import DroneRacingSimEnvTorch as DroneRacingSimEnv, SB3VecEnvWrapper
from .renderer import DroneRacingSimRenderer

__all__ = [
    "QuadrotorDynamics",
    "QuadrotorParams",
    "GateSystem",
    "Gate",
    "DroneRacingSimEnv",
    "SB3VecEnvWrapper",
    "DroneRacingSimRenderer",
]
