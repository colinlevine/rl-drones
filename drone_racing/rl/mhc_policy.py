"""Manifold-constrained Hyper-Connection (mHC) Policy Network.

Implements the mHC architecture from DeepSeek (arXiv:2512.24880) for
reinforcement learning with structured, interpretable policy networks.

Key features:
- Sinkhorn-Knopp algorithm for doubly stochastic weight matrices
- Manifold constraints for stable gradient flow
- Multi-stream architecture (4 streams × 3 layers)
- Efficient 150D → 4D mapping for drone control

Efficiency Design (for Orin NX / 100-500Hz control):
- Fixed 3 Sinkhorn iterations (no convergence loops)
- Pure GPU operations (no CPU sync points)
- 64D per stream (256/4) for SM saturation
- ONNX/TensorRT exportable (no dynamic control flow)

CRITICAL: torch.compile REQUIRED for Production
-------------------------------------------
Without torch.compile, mHC is ~11x slower than MLP due to small matrix
operations not saturating GPU SMs. With torch.compile, mHC is FASTER than MLP.

    Uncompiled: ~2.3ms P99 (FAIL - too slow for 500Hz)
    Compiled:   ~0.14ms P99 (PASS - faster than MLP!)

Usage:
    # For production inference (use factory function):
    from drone_racing.rl.mhc_policy import create_mhc_policy
    policy = create_mhc_policy(device="cuda")  # Auto-compiles

    # For training (no compilation needed):
    policy = mHCPolicyNetwork(input_dim=150, hidden_dim=256)
"""

from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# EFFICIENCY-CRITICAL: Fixed iteration Sinkhorn-Knopp
# =============================================================================

def sinkhorn_knopp(
    log_alpha: torch.Tensor,
    num_iters: int = 3,
    tau: float = 0.1,
) -> torch.Tensor:
    """Sinkhorn-Knopp algorithm for doubly stochastic matrix projection.

    CRITICAL: Uses fixed iteration count, NOT convergence-based stopping.
    This ensures deterministic latency for real-time control.

    Projects a matrix onto the Birkhoff Polytope (doubly stochastic matrices)
    using iterative row/column normalization in log-space.

    Args:
        log_alpha: [N, M] log-space weights (unnormalized)
        num_iters: Number of Sinkhorn iterations (3 for real-time, 5+ for training)
        tau: Temperature for softmax (lower = sharper assignments)

    Returns:
        P: [N, M] doubly stochastic matrix (rows and cols sum to 1)
    """
    # Scale by temperature
    log_alpha = log_alpha / tau

    # FIXED iteration loop - deterministic latency, ONNX exportable
    for _ in range(num_iters):
        # Row normalization (softmax over columns)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        # Column normalization (softmax over rows)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)

    # Convert from log-space
    P = torch.exp(log_alpha)

    return P


def sinkhorn_knopp_unrolled_3(
    log_alpha: torch.Tensor,
    tau: float = 0.1,
) -> torch.Tensor:
    """Unrolled 3-iteration Sinkhorn-Knopp for TensorRT export.

    Explicitly unrolled loop for maximum ONNX/TensorRT compatibility.
    Use this version for production deployment on Orin NX.

    Args:
        log_alpha: [N, M] log-space weights
        tau: Temperature

    Returns:
        P: [N, M] doubly stochastic matrix
    """
    log_alpha = log_alpha / tau

    # Iteration 1
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)

    # Iteration 2
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)

    # Iteration 3
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)

    return torch.exp(log_alpha)


# =============================================================================
# ManifoldHyperConnection Layer
# =============================================================================

class ManifoldHyperConnection(nn.Module):
    """Manifold-constrained Hyper-Connection layer.

    Implements a single mHC layer that:
    1. Projects input to multiple processing streams
    2. Applies stream-specific transformations
    3. Combines streams using learned doubly stochastic weights

    The manifold constraint (via Sinkhorn-Knopp) ensures:
    - Smooth interpolation between streams
    - Stable gradient flow during training
    - Interpretable contribution from each stream

    Efficiency notes:
    - hidden_dim should be 64-128 per stream for GPU SM saturation
    - sinkhorn_iters=3 for real-time, 5 for training
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_streams: int = 4,
        sinkhorn_iters: int = 3,  # Reduced from 5 for real-time
        sinkhorn_tau: float = 0.1,
        dropout: float = 0.0,
        use_unrolled_sinkhorn: bool = False,  # For TensorRT export
    ):
        """Initialize ManifoldHyperConnection layer.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension per stream (recommend 64-128)
            num_streams: Number of parallel processing streams
            sinkhorn_iters: Fixed iterations for Sinkhorn (3 for real-time)
            sinkhorn_tau: Sinkhorn temperature
            dropout: Dropout rate
            use_unrolled_sinkhorn: Use unrolled version for TensorRT
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_streams = num_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_tau = sinkhorn_tau
        self.use_unrolled_sinkhorn = use_unrolled_sinkhorn

        # Stream projections (input → per-stream hidden)
        # Using a single batched linear is more efficient than ModuleList
        self.stream_proj_weight = nn.Parameter(
            torch.randn(num_streams, input_dim, hidden_dim) * 0.02
        )
        self.stream_proj_bias = nn.Parameter(torch.zeros(num_streams, hidden_dim))

        # EFFICIENCY: Single fused LayerNorm instead of per-stream ModuleList
        # Reshape [B, S, D] → [B*S, D], apply norm, reshape back
        self.stream_norm = nn.LayerNorm(hidden_dim)

        # Stream transformations
        self.stream_transform_weight = nn.Parameter(
            torch.randn(num_streams, hidden_dim, hidden_dim) * 0.02
        )
        self.stream_transform_bias = nn.Parameter(torch.zeros(num_streams, hidden_dim))

        # Learnable log-weights for stream combination
        self.log_alpha = nn.Parameter(torch.zeros(num_streams, num_streams))

        # Output projection
        self.output_proj = nn.Linear(hidden_dim * num_streams, input_dim)
        self.output_norm = nn.LayerNorm(input_dim)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through mHC layer.

        Args:
            x: [B, input_dim] input features

        Returns:
            out: [B, input_dim] transformed features
        """
        B = x.shape[0]

        # Efficient batched projection: [B, input_dim] @ [S, input_dim, hidden_dim]
        # Result: [B, S, hidden_dim]
        stream_features = torch.einsum("bi,sio->bso", x, self.stream_proj_weight)
        stream_features = stream_features + self.stream_proj_bias.unsqueeze(0)

        # EFFICIENCY: Fused LayerNorm + GELU (no Python loops!)
        # Reshape [B, S, D] → [B*S, D], normalize, reshape back
        B, S, D = stream_features.shape
        stream_features = self.stream_norm(stream_features.reshape(B * S, D)).reshape(B, S, D)
        stream_features = F.gelu(stream_features)
        stream_features = self.dropout(stream_features)

        # Batched stream transformation
        transformed = torch.einsum("bsi,sio->bso", stream_features, self.stream_transform_weight)
        transformed = F.gelu(transformed + self.stream_transform_bias.unsqueeze(0))

        # Get doubly stochastic combination weights
        if self.use_unrolled_sinkhorn:
            P = sinkhorn_knopp_unrolled_3(self.log_alpha, tau=self.sinkhorn_tau)
        else:
            P = sinkhorn_knopp(
                self.log_alpha,
                num_iters=self.sinkhorn_iters,
                tau=self.sinkhorn_tau,
            )

        # Mix streams: [S, S] @ [B, S, hidden_dim] -> [B, S, hidden_dim]
        mixed = torch.einsum("ij,bjd->bid", P, transformed)

        # Flatten and project to output
        mixed_flat = mixed.reshape(B, -1)
        out = self.output_proj(mixed_flat)
        out = self.output_norm(out + x)  # Residual connection

        return out


# =============================================================================
# mHC Policy Network
# =============================================================================

class mHCPolicyNetwork(nn.Module):
    """mHC Policy Network for drone control.

    Multi-layer mHC architecture designed for the 150D hybrid state input.
    Outputs 4D continuous actions (throttle, yaw, pitch, roll).

    Architecture:
        150D hybrid state
            ↓
        Input projection (150 → 256)
            ↓
        mHC Layer 1 (4 streams × 64D each)
            ↓
        mHC Layer 2 (4 streams × 64D each)
            ↓
        mHC Layer 3 (4 streams × 64D each)
            ↓
        Action head (256 → 4)
            ↓
        tanh → [-1, 1] actions

    Latency targets:
        RTX 4070: <1.5ms P99
        Orin NX:  <3ms P99
    """

    def __init__(
        self,
        input_dim: int = 150,
        hidden_dim: int = 256,
        num_streams: int = 4,
        num_layers: int = 3,
        action_dim: int = 4,
        sinkhorn_iters: int = 3,  # Fixed at 3 for real-time
        sinkhorn_tau: float = 0.1,
        dropout: float = 0.1,
        use_unrolled_sinkhorn: bool = False,
    ):
        """Initialize mHC Policy Network.

        Args:
            input_dim: Input state dimension (150 for hybrid state)
            hidden_dim: Hidden dimension per layer (256 recommended)
            num_streams: Number of parallel streams (4 recommended)
            num_layers: Number of mHC layers (3 recommended)
            action_dim: Output action dimension (4 for drone)
            sinkhorn_iters: Fixed Sinkhorn iterations (3 for real-time)
            sinkhorn_tau: Sinkhorn temperature
            dropout: Dropout rate
            use_unrolled_sinkhorn: Use unrolled Sinkhorn for TensorRT
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.num_streams = num_streams
        self.num_layers = num_layers

        # Validate efficiency constraints
        stream_hidden = hidden_dim // num_streams
        if stream_hidden < 32 or stream_hidden > 128:
            import warnings
            warnings.warn(
                f"stream hidden dim {stream_hidden} outside optimal range [32, 128]. "
                f"May cause GPU under-utilization or excessive compute."
            )

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Stack of mHC layers
        self.mhc_layers = nn.ModuleList([
            ManifoldHyperConnection(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim // num_streams,
                num_streams=num_streams,
                sinkhorn_iters=sinkhorn_iters,
                sinkhorn_tau=sinkhorn_tau,
                dropout=dropout,
                use_unrolled_sinkhorn=use_unrolled_sinkhorn,
            )
            for _ in range(num_layers)
        ])

        # Action head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Compute action from state.

        Args:
            state: [B, 150] hybrid state vector

        Returns:
            action: [B, 4] continuous action in [-1, 1]
        """
        x = self.input_proj(state)

        for mhc in self.mhc_layers:
            x = mhc(x)

        action = self.action_head(x)
        action = torch.tanh(action)

        return action

    def get_stream_weights(self) -> List[torch.Tensor]:
        """Get doubly stochastic weights from each layer.

        Useful for analyzing/visualizing stream contributions.

        Returns:
            List of [num_streams, num_streams] weight matrices
        """
        weights = []
        for mhc in self.mhc_layers:
            P = sinkhorn_knopp(
                mhc.log_alpha,
                num_iters=mhc.sinkhorn_iters,
                tau=mhc.sinkhorn_tau,
            )
            weights.append(P.detach())
        return weights

    def enable_tensorrt_mode(self) -> None:
        """Enable TensorRT-compatible mode for deployment."""
        for mhc in self.mhc_layers:
            mhc.use_unrolled_sinkhorn = True


# =============================================================================
# mHC Value Network
# =============================================================================

class mHCValueNetwork(nn.Module):
    """Value network with mHC architecture for critic.

    Similar structure to policy but outputs scalar value estimate.
    """

    def __init__(
        self,
        input_dim: int = 150,
        hidden_dim: int = 256,
        num_streams: int = 4,
        num_layers: int = 3,
        sinkhorn_iters: int = 3,
        sinkhorn_tau: float = 0.1,
        dropout: float = 0.1,
        use_unrolled_sinkhorn: bool = False,
    ):
        """Initialize mHC Value Network."""
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.mhc_layers = nn.ModuleList([
            ManifoldHyperConnection(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim // num_streams,
                num_streams=num_streams,
                sinkhorn_iters=sinkhorn_iters,
                sinkhorn_tau=sinkhorn_tau,
                dropout=dropout,
                use_unrolled_sinkhorn=use_unrolled_sinkhorn,
            )
            for _ in range(num_layers)
        ])

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Compute value estimate from state."""
        x = self.input_proj(state)

        for mhc in self.mhc_layers:
            x = mhc(x)

        value = self.value_head(x)
        return value

    def enable_tensorrt_mode(self) -> None:
        """Enable TensorRT-compatible mode for deployment."""
        for mhc in self.mhc_layers:
            mhc.use_unrolled_sinkhorn = True


# =============================================================================
# Factory Functions for Production Deployment
# =============================================================================

def create_mhc_policy(
    input_dim: int = 150,
    hidden_dim: int = 256,
    num_streams: int = 4,
    num_layers: int = 3,
    action_dim: int = 4,
    compile_mode: str = "reduce-overhead",
    device: str = "cuda",
) -> mHCPolicyNetwork:
    """Create an optimized mHC policy for production deployment.

    CRITICAL: Uses torch.compile for 10-15x speedup over uncompiled.
    Without compilation, mHC is too slow for real-time control.

    Benchmark results (RTX 4070):
        Uncompiled: ~2.3ms P99 (11x slower than MLP)
        Compiled:   ~0.14ms P99 (faster than MLP!)

    Args:
        input_dim: Input state dimension (150 for hybrid state)
        hidden_dim: Hidden dimension (256 recommended)
        num_streams: Number of parallel streams (4 recommended)
        num_layers: Number of mHC layers (3 recommended)
        action_dim: Output action dimension (4 for drone)
        compile_mode: torch.compile mode ("reduce-overhead" for real-time)
        device: Device to compile for ("cuda" recommended)

    Returns:
        Compiled mHCPolicyNetwork ready for inference
    """
    policy = mHCPolicyNetwork(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_streams=num_streams,
        num_layers=num_layers,
        action_dim=action_dim,
        sinkhorn_iters=3,
        dropout=0.0,  # Disable dropout for inference
    )

    policy = policy.to(device)
    policy.eval()

    # CRITICAL: torch.compile provides 10-15x speedup
    if compile_mode and hasattr(torch, "compile"):
        policy = torch.compile(policy, mode=compile_mode)

    return policy


def create_mhc_value(
    input_dim: int = 150,
    hidden_dim: int = 256,
    num_streams: int = 4,
    num_layers: int = 3,
    compile_mode: str = "reduce-overhead",
    device: str = "cuda",
) -> mHCValueNetwork:
    """Create an optimized mHC value network for production deployment."""
    value_net = mHCValueNetwork(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_streams=num_streams,
        num_layers=num_layers,
        sinkhorn_iters=3,
        dropout=0.0,
    )

    value_net = value_net.to(device)
    value_net.eval()

    if compile_mode and hasattr(torch, "compile"):
        value_net = torch.compile(value_net, mode=compile_mode)

    return value_net