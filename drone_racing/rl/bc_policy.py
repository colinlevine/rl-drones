"""Behavioral cloning policy network for RL warm-start.

mHC policy trained via supervised learning on human pilot demonstrations.
Architecture uses mHCPolicyNetwork for compatibility with mHCActorCriticPolicy.
"""

import torch
import torch.nn as nn

from .mhc_policy import mHCPolicyNetwork


class BCPolicy(nn.Module):
    """mHC policy for behavioral cloning.

    Architecture: 150D → mHC (4 streams × 3 layers × 256D) → 4D
    Uses mHCPolicyNetwork for weight transfer to mHCActorCriticPolicy.

    Input: 150D hybrid state from PerceptionModelV2
        - pose [6]: gate pose estimate
        - covariance [6]: pose uncertainty
        - corner_conf [4]: corner detection confidence
        - velocity [6]: estimated velocity (zeros for BC)
        - latent [128]: scene context features

    Output: 4D action in [-1, 1]
        - thrust: +1=up (max thrust), -1=down (no thrust)
        - yaw: -1=left, +1=right
        - pitch: -1=forward, +1=backward
        - roll: -1=left, +1=right
    """

    def __init__(
        self,
        obs_dim: int = 150,
        action_dim: int = 4,
        hidden_dim: int = 256,
        num_streams: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        """Initialize BC policy.

        Args:
            obs_dim: Observation dimension (150 for V2 hybrid state)
            action_dim: Action dimension (4 for drone control)
            hidden_dim: Hidden dimension for mHC layers
            num_streams: Number of parallel streams per mHC layer
            num_layers: Number of mHC layers
            dropout: Dropout rate (for training regularization)
        """
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_streams = num_streams
        self.num_layers = num_layers

        # mHC policy network
        self.mhc = mHCPolicyNetwork(
            input_dim=obs_dim,
            hidden_dim=hidden_dim,
            num_streams=num_streams,
            num_layers=num_layers,
            action_dim=action_dim,
            dropout=dropout,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            obs: Observation tensor [B, 150]

        Returns:
            action: Action tensor [B, 4] in [-1, 1]
        """
        return self.mhc(obs)

    def get_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Get action for inference (same as forward, for compatibility).

        Args:
            obs: Observation tensor [B, 150]

        Returns:
            action: Action tensor [B, 4] in [-1, 1]
        """
        return self.forward(obs)

    @torch.no_grad()
    def predict(
        self, obs: torch.Tensor, deterministic: bool = True
    ) -> tuple[torch.Tensor, None]:
        """Predict action for SB3-style interface.

        Args:
            obs: Observation tensor [B, 150]
            deterministic: Ignored (BC is always deterministic)

        Returns:
            Tuple of (action [B, 4], None)
        """
        return self.forward(obs), None

    def get_stream_weights(self):
        """Get Sinkhorn weights from mHC layers for visualization."""
        return self.mhc.get_stream_weights()


def load_bc_policy(
    checkpoint_path: str,
    device: str = "cuda",
    use_compile: bool = True,
    hidden_dim: int = 256,
    num_streams: int = 4,
    num_layers: int = 3,
) -> BCPolicy:
    """Load trained BC policy from checkpoint.

    Args:
        checkpoint_path: Path to BC policy checkpoint
        device: Device to load model on
        use_compile: Whether to compile with torch.compile
        hidden_dim: Hidden dimension for mHC layers
        num_streams: Number of parallel streams per mHC layer
        num_layers: Number of mHC layers

    Returns:
        Loaded BC policy
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "policy_state_dict" in checkpoint:
        state_dict = checkpoint["policy_state_dict"]
    else:
        state_dict = checkpoint

    # Create policy with same architecture
    policy = BCPolicy(
        hidden_dim=hidden_dim,
        num_streams=num_streams,
        num_layers=num_layers,
        dropout=0.0,  # Disable dropout for inference
    )
    policy.load_state_dict(state_dict)
    policy.to(device)
    policy.eval()

    # Compile for inference
    if use_compile and hasattr(torch, "compile"):
        try:
            policy = torch.compile(policy, mode="reduce-overhead")
        except Exception as e:
            print(f"Warning: torch.compile failed: {e}")

    return policy
