"""
Hyperbolic Gated DeltaNet LLM.

Language model using HGDN blocks. Same interface as MinimalLLM and
GatedDeltaNetLLM so it plugs directly into the training infrastructure.
"""

import math
import torch
import torch.nn as nn
from models.hyperbolic_gated_delta_net import HyperbolicGatedDeltaNetBlock


class HyperbolicGatedDeltaNetLLM(nn.Module):
    """Language model using Hyperbolic Gated DeltaNet blocks."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_dropout = nn.Dropout(config.dropout)

        expand_k = getattr(config, 'expand_k', 1.0)
        expand_v = getattr(config, 'expand_v', 1.0)
        conv_size = getattr(config, 'conv_size', 4)
        chunk_size = getattr(config, 'chunk_size', 64)
        init_curvature = getattr(config, 'init_curvature', 1.0)
        use_curvature_gating = getattr(config, 'use_curvature_gating', True)

        self.blocks = nn.ModuleList([
            HyperbolicGatedDeltaNetBlock(
                d_model=config.d_model,
                num_heads=config.n_heads,
                d_ff=config.d_ff,
                expand_k=expand_k,
                expand_v=expand_v,
                conv_size=conv_size,
                chunk_size=chunk_size,
                init_curvature=init_curvature,
                use_curvature_gating=use_curvature_gating,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])

        self.norm = nn.RMSNorm(config.d_model)
        self.output_dropout = nn.Dropout(config.dropout)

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
        x = self.token_embedding(x) * math.sqrt(self.config.d_model)
        x = self.position_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = self.output_dropout(x)
        return self.lm_head(x)
