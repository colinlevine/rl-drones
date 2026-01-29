"""Causal Transformer head for temporal sequence modeling.

This module is a stub for Phase 2 implementation.
"""

import torch
import torch.nn as nn


class CausalTransformerHead(nn.Module):
    """Causal Transformer for processing temporal sequences of features.

    Used in Phase 2 to process sequences of image features for control prediction.
    Implements causal attention to ensure predictions only depend on past frames.

    This is a stub - full implementation in Phase 2.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 64,
    ):
        """Initialize causal transformer.

        Args:
            feature_dim: Input feature dimension from backbone
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            hidden_dim: Feedforward hidden dimension
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.max_seq_len = max_seq_len

        # Positional encoding
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_seq_len, feature_dim) * 0.02
        )

        # Transformer encoder with causal masking
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Causal mask (upper triangular)
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(max_seq_len, max_seq_len) * float("-inf"),
                diagonal=1,
            ),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Process sequence of features with causal attention.

        Args:
            features: Input tensor of shape [B, T, feature_dim]

        Returns:
            Output tensor of shape [B, T, feature_dim]
        """
        B, T, _ = features.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max {self.max_seq_len}"

        # Add positional encoding
        x = features + self.pos_embedding[:, :T, :]

        # Apply causal transformer
        mask = self.causal_mask[:T, :T]
        output = self.transformer(x, mask=mask)

        return output

    def get_last_output(self, features: torch.Tensor) -> torch.Tensor:
        """Get output for the last timestep only.

        Useful for inference where we only need the current prediction.

        Args:
            features: Input tensor of shape [B, T, feature_dim]

        Returns:
            Output tensor of shape [B, feature_dim]
        """
        output = self.forward(features)
        return output[:, -1, :]
