"""
MonoRace-style drone racing simulator.

High-throughput physics-based simulation for RL training.
"""

from .dynamics import QuadrotorDynamics, QuadrotorState
from .gates import Gate, GateSystem
from .env import DroneRacingSimEnv
from .renderer import DroneRacingSimRenderer

__all__ = [
    "QuadrotorDynamics",
    "QuadrotorState",
    "Gate",
    "GateSystem",
    "DroneRacingSimEnv",
    "DroneRacingSimRenderer",
]
