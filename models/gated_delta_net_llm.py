"""
Gated DeltaNet LLM — Language model using GatedDeltaNet blocks.

This is the equivalent of MinimalLLM but using GatedDeltaNet attention
instead of standard multi-head attention. It serves as the baseline
for comparing against other variants (e.g., Hyperbolic GatedDeltaNet).

No RoPE is used because GatedDeltaNet uses short convolutions and
recurrent state instead of positional encodings.
"""

import math
import torch
import torch.nn as nn
from typing import Optional
from models.gated_delta_net import GatedDeltaNetBlock


class GatedDeltaNetLLM(nn.Module):
    """Language model using Gated DeltaNet blocks."""

    def __init__(self, config):
        """
        Args:
            config: A config object with attributes:
                - vocab_size (int)
                - d_model (int)
                - n_heads (int)
                - n_layers (int)
                - d_ff (int)
                - dropout (float)
                - expand_k (float, optional, default=1.0)
                - expand_v (float, optional, default=1.0)
                - conv_size (int, optional, default=4)
                - chunk_size (int, optional, default=64)
        """
        super().__init__()
        self.config = config

        # Token embeddings (no positional embedding needed for delta-rule models)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_dropout = nn.Dropout(config.dropout)

        # Gated DeltaNet blocks
        expand_k = getattr(config, 'expand_k', 1.0)
        expand_v = getattr(config, 'expand_v', 1.0)
        conv_size = getattr(config, 'conv_size', 4)
        chunk_size = getattr(config, 'chunk_size', 64)

        self.blocks = nn.ModuleList([
            GatedDeltaNetBlock(
                d_model=config.d_model,
                num_heads=config.n_heads,
                d_ff=config.d_ff,
                expand_k=expand_k,
                expand_v=expand_v,
                conv_size=conv_size,
                chunk_size=chunk_size,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])

        # Output layers
        self.norm = nn.RMSNorm(config.d_model)
        self.output_dropout = nn.Dropout(config.dropout)

        # Language modeling head (tied with embeddings)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L) token ids
        Returns:
            logits: (B, L, vocab_size)
        """
        # Token embeddings (scaled)
        x = self.token_embedding(x) * math.sqrt(self.config.d_model)
        x = self.position_dropout(x)

        # Pass through Gated DeltaNet blocks
        use_checkpointing = getattr(self.config, 'use_checkpointing', False)
        for block in self.blocks:
            if use_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # Output projection
        x = self.norm(x)
        x = self.output_dropout(x)
        logits = self.lm_head(x)

        return logits
