"""RLGym 2.0 reinforcement learning module for drone racing.

Provides a complete RL training framework targeting DCL (Drone Champions League)
running via Steam/Proton on Linux.
"""

from .actions import LinuxGamepadHandler
from .env import DroneRacingEnv
from .obs_builders import PerceptionObsBuilder
from .rewards import RacingReward
from .state_setters import DCLResetter
from .terminal_conditions import EndCondition

__all__ = [
    "DroneRacingEnv",
    "LinuxGamepadHandler",
    "PerceptionObsBuilder",
    "RacingReward",
    "DCLResetter",
    "EndCondition",
]
