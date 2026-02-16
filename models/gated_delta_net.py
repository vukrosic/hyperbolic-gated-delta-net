"""
Gated DeltaNet — Pure PyTorch Implementation
=============================================

A faithful re-implementation of the Gated Delta Rule linear attention mechanism
from the reference code, using only PyTorch primitives (no fla dependency).

Key components:
  1. Short 1D causal convolution on Q, K, V
  2. L2-normalized Q, K
  3. Mamba-style data-dependent gating (A_log, dt_bias)
  4. Beta-gated delta rule recurrence
  5. RMSNorm + SiLU output gating

The recurrence is computed via a chunkwise algorithm:
  - Within each chunk: quadratic (materialized) attention with causal mask
  - Between chunks: recurrent state propagation (S matrix)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ShortConv1d(nn.Module):
    """Causal 1D depthwise convolution with optional SiLU activation."""

    def __init__(self, d: int, kernel_size: int = 4, activation: bool = True):
        super().__init__()
        self.conv = nn.Conv1d(
            d, d, kernel_size=kernel_size,
            padding=kernel_size - 1,  # causal: pad left only
            groups=d, bias=True,
        )
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D) -> (B, L, D)"""
        # Conv1d expects (B, D, L)
        x = x.transpose(1, 2)
        x = self.conv(x)
        # Remove the right-padding to keep causal
        x = x[:, :, :x.size(2) - (self.conv.kernel_size[0] - 1)]
        x = x.transpose(1, 2)
        if self.activation:
            x = F.silu(x)
        return x


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize along the last dimension."""
    return x / (x.norm(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        x = (x.float() / rms).to(x.dtype)
        return x * self.weight


# ---------------------------------------------------------------------------
# Chunk-wise Gated Delta Rule
# ---------------------------------------------------------------------------

def chunk_gated_delta_rule(
    q: torch.Tensor,         # (B, H, L, dk)
    k: torch.Tensor,         # (B, H, L, dk)
    v: torch.Tensor,         # (B, H, L, dv)
    beta: torch.Tensor,      # (B, H, L)
    gk: torch.Tensor,        # (B, H, L)   — log-space decay gates
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Chunkwise computation of the gated delta rule recurrence.

    The delta rule update (per step) is:
        S_t = diag(g_t) * S_{t-1} + beta_t * (v_t - S_{t-1}^T k_t) k_t^T
        o_t = q_t^T S_t

    We split the sequence into chunks of length C and compute:
      - Intra-chunk: quadratic attention with cumulative gating + delta correction
      - Inter-chunk: recurrent state S carried forward
    """
    B, H, L, dk = q.shape
    dv = v.shape[-1]

    # Try to use fused Triton kernel first
    try:
        from models.kernels.gated_delta_kernel import gated_delta_rule_fwd
        # The kernel handles the whole sequence.
        # We need to pass Beta and G (decay).
        # gk input is log-space decay. Kernel expects decay factor g \in [0, 1].
        
        # We need to compute g = exp(gk).
        # Also, the kernel assumes contiguous inputs?
        # Let's ensure they are.
        
        o = gated_delta_rule_fwd(q, k, v, beta, gk.exp())
        return o
    except Exception as e:
        # print(f"Triton kernel failed or not found: {e}")
        pass

    # Fallback: Compiled Chunkwise Recurrence
    
    # Pad sequence to a multiple of chunk_size
    pad = (chunk_size - L % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
        gk = F.pad(gk, (0, pad))

    L_padded = q.shape[2]
    num_chunks = L_padded // chunk_size

    # Reshape into chunks: (B, H, num_chunks, C, d)
    q = q.reshape(B, H, num_chunks, chunk_size, dk)
    k = k.reshape(B, H, num_chunks, chunk_size, dk)
    v = v.reshape(B, H, num_chunks, chunk_size, dv)
    beta = beta.reshape(B, H, num_chunks, chunk_size)
    gk = gk.reshape(B, H, num_chunks, chunk_size)

    outputs = []
    # Initialize recurrent state
    S = q.new_zeros(B, H, dk, dv)

    for c in range(num_chunks):
        q_c = q[:, :, c]    # (B, H, C, dk)
        k_c = k[:, :, c]    # (B, H, C, dk)
        v_c = v[:, :, c]    # (B, H, C, dv)
        beta_c = beta[:, :, c]  # (B, H, C)
        gk_c = gk[:, :, c]     # (B, H, C)

        # Step-by-step recurrence within the chunk using compiled kernel
        # This replaces the slow Python loop with a fused CUDA kernel call via torch.compile
        o_c, S_local = _compiled_chunk_step(q_c, k_c, v_c, beta_c, gk_c, S.clone(), chunk_size)
        
        # Update recurrent state for next chunk
        S = S_local

        outputs.append(o_c)

    # Concatenate chunks and trim padding
    o = torch.cat(outputs, dim=2)  # (B, H, L_padded, dv)
    o = o[:, :, :L]  # trim padding

    return o

@torch.compile(fullgraph=True)
def _compiled_chunk_step(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    beta_c: torch.Tensor,
    gk_c: torch.Tensor,
    S_init: torch.Tensor,
    chunk_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compiled inner loop for chunk recurrence.
    Compiling this fuses the chunk_size loop into a single CUDA kernel.
    """
    B, H, _, dv = v_c.shape
    # We need to manually unbind or loop. 
    # Since chunk_size is constant (64), unrolling or looping in compiled region works.
    
    o_c = []
    S = S_init
    
    # Iterate over time steps in the chunk
    for t in range(chunk_size):
        g_t = gk_c[:, :, t].exp()  # (B, H)
        
        # Decay
        S = S * g_t.unsqueeze(-1).unsqueeze(-1)
        
        k_t = k_c[:, :, t]
        v_t = v_c[:, :, t]
        b_t = beta_c[:, :, t]
        
        # S^T k_t
        Sk = torch.einsum('bhde,bhe->bhd', S.transpose(-1, -2), k_t)
        delta = v_t - Sk
        
        # Update S
        S = S + b_t.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bhe,bhd->bhed', k_t, delta)
        
        # Output
        o_t = torch.einsum('bhe,bhed->bhd', q_c[:, :, t], S)
        o_c.append(o_t)
        
    return torch.stack(o_c, dim=2), S


# ---------------------------------------------------------------------------
# Gated DeltaNet Attention Module
# ---------------------------------------------------------------------------

class GatedDeltaNet(nn.Module):
    """
    Gated DeltaNet attention layer — Pure PyTorch.

    This replaces standard multi-head attention in a transformer block.
    It uses the gated delta rule recurrence (linear complexity at inference,
    chunk-wise quadratic during training) with:
      - Short causal convolutions on Q, K, V
      - L2-normalized Q, K
      - Mamba-style gating (A_log, dt_bias -> log-space decay)
      - Beta (write strength) projection
      - Output gating: RMSNorm + SiLU gate
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        conv_size: int = 4,
        chunk_size: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.chunk_size = chunk_size

        self.key_dim = int(d_model * expand_k)
        self.value_dim = int(d_model * expand_v)
        self.head_qk_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        assert self.key_dim % num_heads == 0, "key_dim must be divisible by num_heads"
        assert self.value_dim % num_heads == 0, "value_dim must be divisible by num_heads"

        # Projections
        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, d_model, bias=False)

        # Short causal convolutions
        self.q_conv = ShortConv1d(self.key_dim, conv_size, activation=True)
        self.k_conv = ShortConv1d(self.key_dim, conv_size, activation=True)
        self.v_conv = ShortConv1d(self.value_dim, conv_size, activation=True)

        # Gating projections
        # gk: Mamba-style gate -> log-space decay
        self.gk_proj = nn.Linear(d_model, num_heads, bias=False)
        # beta: write strength
        self.b_proj = nn.Linear(d_model, num_heads, bias=True)

        # Mamba-style gate parameters
        A = torch.empty(num_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(
            torch.rand(num_heads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # Output normalization + gate
        self.o_norm = RMSNorm(self.head_v_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
        Returns:
            output: (B, L, D)
        """
        B, L, D = x.shape

        # Project and apply short convolutions
        q = self.q_conv(self.q_proj(x))   # (B, L, key_dim)
        k = self.k_conv(self.k_proj(x))   # (B, L, key_dim)
        v = self.v_conv(self.v_proj(x))   # (B, L, value_dim)

        # Reshape to multi-head: (B, L, H*d) -> (B, H, L, d)
        q = q.reshape(B, L, self.num_heads, self.head_qk_dim).transpose(1, 2)
        k = k.reshape(B, L, self.num_heads, self.head_qk_dim).transpose(1, 2)
        v = v.reshape(B, L, self.num_heads, self.head_v_dim).transpose(1, 2)

        # L2 normalize Q, K
        q = l2_norm(q)
        k = l2_norm(k)

        # Cast to same dtype as v for stability
        q = q.to(v.dtype)
        k = k.to(v.dtype)

        # Compute gating (Mamba-style): gk is log-space decay per head
        gk = self.gk_proj(x).float()                         # (B, L, H)
        gk = -self.A_log.float().exp() * F.softplus(gk + self.dt_bias)  # (B, L, H)
        gk = gk.transpose(1, 2)                               # (B, H, L)

        # Compute beta (write strength)
        beta = self.b_proj(x).float().sigmoid()  # (B, L, H)
        beta = beta.transpose(1, 2)              # (B, H, L)

        # Apply chunk-wise gated delta rule
        o = chunk_gated_delta_rule(q, k, v, beta, gk, chunk_size=self.chunk_size)
        # o: (B, H, L, dv)

        # Rearrange: (B, H, L, dv) -> (B, L, H, dv)
        o = o.transpose(1, 2)

        # Output gating: RMSNorm per head, then SiLU gate
        g = self.g_proj(x)  # (B, L, value_dim)
        g = g.reshape(B, L, self.num_heads, self.head_v_dim)

        # Norm per head
        o = self.o_norm(o)  # (B, L, H, dv)
        # Gate: element-wise multiply with SiLU(g)
        o = o * F.silu(g)

        # Reshape back: (B, L, H, dv) -> (B, L, value_dim)
        o = o.reshape(B, L, self.value_dim)

        # Final output projection
        o = self.o_proj(o)

        return o


# ---------------------------------------------------------------------------
# Gated DeltaNet Transformer Block
# ---------------------------------------------------------------------------

class GatedDeltaNetBlock(nn.Module):
    """Transformer block with GatedDeltaNet attention + feed-forward."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        conv_size: int = 4,
        chunk_size: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        from .components import SquaredReLUFeedForward

        self.attn = GatedDeltaNet(
            d_model=d_model,
            num_heads=num_heads,
            expand_k=expand_k,
            expand_v=expand_v,
            conv_size=conv_size,
            chunk_size=chunk_size,
        )
        self.ff = SquaredReLUFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention
        x = x + self.dropout(self.attn(self.norm1(x)))
        # Pre-norm feed-forward
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x
