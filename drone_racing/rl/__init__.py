"""RLGym 2.0 reinforcement learning module for drone racing.

Provides a complete RL training framework targeting DCL (Drone Champions League)
running via Steam/Proton on Linux.

V1 (Legacy):
    - PerceptionObsBuilder: 2080D stacked features (4 frames × 520D)
    - DroneRacingEnv: Gymnasium environment with V1 observations

V2 (Modern Hybrid):
    - PerceptionObsBuilderV2: 150D hybrid state (pose + corners + latent)
    - mHCPolicyNetwork: Manifold-constrained hyper-connection policy
    - mHCActorCriticPolicy: SB3-compatible mHC policy wrapper
    - DroneRacingEnv with use_v2=True: V2 mode environment
"""

from .actions import LinuxGamepadHandler
from .env import DroneRacingEnv, make_env, make_env_v2
from .obs_builders import PerceptionObsBuilder, TOTAL_OBS_DIM
from .obs_builders_v2 import PerceptionObsBuilderV2, TOTAL_OBS_DIM_V2
from .rewards import RacingReward
from .rewards_v2 import RacingRewardV2
from .state_setters import DCLResetter
from .terminal_conditions import EndCondition
from .mhc_policy import (
    mHCPolicyNetwork,
    mHCValueNetwork,
    ManifoldHyperConnection,
    sinkhorn_knopp,
    create_mhc_policy,
    create_mhc_value,
)
from .bc_policy import BCPolicy, load_bc_policy

# SB3 policy wrapper (lazy import to avoid requiring SB3 for basic usage)
def __getattr__(name):
    if name == "mHCActorCriticPolicy":
        from .custom_policy import mHCActorCriticPolicy
        return mHCActorCriticPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Environment
    "DroneRacingEnv",
    "make_env",
    "make_env_v2",
    # V1 observation builder
    "PerceptionObsBuilder",
    "TOTAL_OBS_DIM",
    # V2 observation builder
    "PerceptionObsBuilderV2",
    "TOTAL_OBS_DIM_V2",
    # mHC Policy (V2)
    "mHCPolicyNetwork",
    "mHCValueNetwork",
    "ManifoldHyperConnection",
    "sinkhorn_knopp",
    "create_mhc_policy",  # Factory for compiled policy
    "create_mhc_value",   # Factory for compiled value network
    "mHCActorCriticPolicy",
    # BC Policy
    "BCPolicy",
    "load_bc_policy",
    # Components
    "LinuxGamepadHandler",
    "RacingReward",
    "RacingRewardV2",
    "DCLResetter",
    "EndCondition",
]
