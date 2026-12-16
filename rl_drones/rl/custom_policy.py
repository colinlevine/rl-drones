"""Stable-Baselines3 compatible mHC Actor-Critic Policy.

Wraps the mHC policy and value networks into SB3's ActorCriticPolicy interface
for seamless integration with PPO training.
"""

from typing import Any, Dict, List, Optional, Tuple, Type, Union

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.distributions import (
    DiagGaussianDistribution,
    Distribution,
)

from .mhc_policy import mHCPolicyNetwork, mHCValueNetwork


class IdentityExtractor(BaseFeaturesExtractor):
    """Identity feature extractor (pass-through).

    Used when the observation is already the hybrid state vector
    and no additional feature extraction is needed.
    """

    def __init__(self, observation_space: gym.spaces.Box):
        super().__init__(observation_space, features_dim=observation_space.shape[0])

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return observations


class mHCActorCriticPolicy(ActorCriticPolicy):
    """SB3-compatible Actor-Critic policy using mHC networks.

    Integrates mHCPolicyNetwork (actor) and mHCValueNetwork (critic)
    with Stable-Baselines3's PPO implementation.

    The policy uses a Diagonal Gaussian distribution for continuous
    actions, with learnable log standard deviations.

    Usage with SB3:
        from stable_baselines3 import PPO
        from rl_drones.rl.custom_policy import mHCActorCriticPolicy

        model = PPO(
            mHCActorCriticPolicy,
            env,
            policy_kwargs=dict(
                hidden_dim=256,
                num_streams=4,
                num_layers=3,
            ),
        )
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Schedule,
        # mHC-specific parameters
        hidden_dim: int = 256,
        num_streams: int = 4,
        num_layers: int = 3,
        sinkhorn_iters: int = 5,
        sinkhorn_tau: float = 0.1,
        dropout: float = 0.1,
        log_std_init: float = -1.0,
        # Standard SB3 parameters
        ortho_init: bool = False,
        use_sde: bool = False,
        squash_output: bool = False,
        features_extractor_class: Type[BaseFeaturesExtractor] = IdentityExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        share_features_extractor: bool = True,
        normalize_images: bool = False,
        optimizer_class: Type[torch.optim.Optimizer] = torch.optim.AdamW,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """Initialize mHC Actor-Critic Policy.

        Args:
            observation_space: Gym observation space (Box(150,))
            action_space: Gym action space (Box(4,))
            lr_schedule: Learning rate schedule
            hidden_dim: Hidden dimension for mHC networks
            num_streams: Number of streams per mHC layer
            num_layers: Number of mHC layers
            sinkhorn_iters: Sinkhorn iterations
            sinkhorn_tau: Sinkhorn temperature
            dropout: Dropout rate
            log_std_init: Initial log standard deviation
            ortho_init: Use orthogonal initialization (not used for mHC)
            use_sde: Use State-Dependent Exploration (not implemented)
            squash_output: Squash action output (handled by tanh in mHC)
            features_extractor_class: Feature extractor class
            features_extractor_kwargs: Feature extractor kwargs
            share_features_extractor: Share features between actor/critic
            normalize_images: Normalize images (not used)
            optimizer_class: Optimizer class
            optimizer_kwargs: Optimizer kwargs
        """
        # Store mHC parameters before super().__init__
        self._mhc_hidden_dim = hidden_dim
        self._mhc_num_streams = num_streams
        self._mhc_num_layers = num_layers
        self._mhc_sinkhorn_iters = sinkhorn_iters
        self._mhc_sinkhorn_tau = sinkhorn_tau
        self._mhc_dropout = dropout
        self._log_std_init = log_std_init

        # Default optimizer kwargs
        if optimizer_kwargs is None:
            optimizer_kwargs = {"weight_decay": 1e-5}

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            ortho_init=ortho_init,
            use_sde=use_sde,
            squash_output=squash_output,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            share_features_extractor=share_features_extractor,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )

    def _build_mlp_extractor(self) -> None:
        """Build the mHC actor and critic networks."""
        input_dim = self.features_dim  # 150 for hybrid state
        action_dim = self.action_space.shape[0]  # 4 for drone control

        # mHC Policy (Actor) - outputs action mean
        self.policy_net = mHCPolicyNetwork(
            input_dim=input_dim,
            hidden_dim=self._mhc_hidden_dim,
            num_streams=self._mhc_num_streams,
            num_layers=self._mhc_num_layers,
            action_dim=action_dim,
            sinkhorn_iters=self._mhc_sinkhorn_iters,
            sinkhorn_tau=self._mhc_sinkhorn_tau,
            dropout=self._mhc_dropout,
        )

        # mHC Value (Critic)
        self.value_net = mHCValueNetwork(
            input_dim=input_dim,
            hidden_dim=self._mhc_hidden_dim,
            num_streams=self._mhc_num_streams,
            num_layers=self._mhc_num_layers,
            sinkhorn_iters=self._mhc_sinkhorn_iters,
            sinkhorn_tau=self._mhc_sinkhorn_tau,
            dropout=self._mhc_dropout,
        )

        # Learnable log standard deviation for Gaussian policy
        self.log_std = nn.Parameter(
            torch.ones(action_dim) * self._log_std_init,
            requires_grad=True,
        )

        # Action distribution
        self.action_dist = DiagGaussianDistribution(action_dim)

        # Dummy attributes for SB3 compatibility (we don't use these)
        self.mlp_extractor = nn.Identity()

    def _build(self, lr_schedule: Schedule) -> None:
        """Build networks and setup optimizer."""
        self._build_mlp_extractor()

        # No separate action_net/value_net in our implementation
        # (they're built into policy_net and value_net)
        self.action_net = nn.Identity()

        # Setup optimizer
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning actions, values, and log probs.

        Args:
            obs: [B, 150] observations
            deterministic: If True, return mean action (no sampling)

        Returns:
            actions: [B, 4] sampled or mean actions
            values: [B, 1] value estimates
            log_probs: [B] log probabilities of actions
        """
        features = self.extract_features(obs)

        # Get action distribution
        distribution = self._get_action_dist_from_features(features)

        # Sample or take mean
        if deterministic:
            actions = distribution.mode()
        else:
            actions = distribution.sample()

        # Compute log probability
        log_probs = distribution.log_prob(actions)

        # Get value estimate
        values = self.value_net(features)

        return actions, values, log_probs

    def _get_action_dist_from_features(
        self, features: torch.Tensor
    ) -> Distribution:
        """Get action distribution from features.

        Args:
            features: [B, 150] extracted features

        Returns:
            Diagonal Gaussian distribution over actions
        """
        # Get action mean from policy network
        mean_actions = self.policy_net(features)

        # The mHC policy already applies tanh, but we work in unbounded space
        # for the Gaussian, then clip. Alternative: use squashed Gaussian.
        # For simplicity, we use bounded mean with learned std.

        # Expand log_std to batch size
        log_std = self.log_std.expand(features.shape[0], -1)

        return self.action_dist.proba_distribution(mean_actions, log_std)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Evaluate actions for PPO update.

        Args:
            obs: [B, 150] observations
            actions: [B, 4] actions to evaluate

        Returns:
            values: [B, 1] value estimates
            log_probs: [B] log probabilities
            entropy: [B] entropy of distribution (optional)
        """
        features = self.extract_features(obs)

        # Get distribution
        distribution = self._get_action_dist_from_features(features)

        # Evaluate
        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()
        values = self.value_net(features)

        return values, log_probs, entropy

    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict value for given observations.

        Args:
            obs: [B, 150] observations

        Returns:
            values: [B, 1] value estimates
        """
        features = self.extract_features(obs)
        return self.value_net(features)

    def get_distribution(
        self, obs: torch.Tensor
    ) -> Distribution:
        """Get action distribution for given observations.

        Args:
            obs: [B, 150] observations

        Returns:
            Action distribution
        """
        features = self.extract_features(obs)
        return self._get_action_dist_from_features(features)

    def get_stream_weights(self) -> Dict[str, List[torch.Tensor]]:
        """Get Sinkhorn weights from all mHC layers.

        Useful for analysis and visualization.

        Returns:
            Dict with 'policy' and 'value' keys, each containing
            list of weight matrices per layer.
        """
        return {
            "policy": self.policy_net.get_stream_weights(),
            "value": self.value_net.get_stream_weights(),
        }


def load_ppo_checkpoint(
    path: Union[str, Any],
    env: Optional[Any] = None,
    device: Union[torch.device, str] = "auto",
    custom_objects: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
):
    """Load an SB3 PPO checkpoint, falling back to mHCActorCriticPolicy if renamed."""
    from stable_baselines3 import PPO

    merged = dict(custom_objects or {})
    if "policy_class" not in merged:
        try:
            return PPO.load(path, env=env, device=device, custom_objects=merged or None, **kwargs)
        except ModuleNotFoundError:
            merged["policy_class"] = mHCActorCriticPolicy
    return PPO.load(path, env=env, device=device, custom_objects=merged, **kwargs)
