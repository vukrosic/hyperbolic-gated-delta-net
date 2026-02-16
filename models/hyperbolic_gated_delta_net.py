"""
Hyperbolic Gated DeltaNet (HGDN) — Pure PyTorch Implementation
===============================================================

Implements the theoretical proposal from hyperbolic-gated-delta-net.md:
  - State S lives on a Product of Poincaré Balls (one per head)
  - Delta rule updates happen in tangent space (TSPT)
  - Hyperbolic Spectral Normalization (HSN) prevents boundary catastrophe
  - Curvature-Gated Erasure protects deep memories
  - Learnable curvature c adapts capacity to task complexity

Key difference from GatedDeltaNet: the state matrix columns are treated
as points in the Poincaré ball B_c^dk. Updates are computed via:
  1. Log map: project state to tangent space at origin
  2. Apply decay + delta update in tangent space (Euclidean)
  3. Exp map: wrap result back onto the manifold
  4. HSN: smooth radial contraction for numerical stability
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .gated_delta_net import ShortConv1d, l2_norm, RMSNorm


# ---------------------------------------------------------------------------
# Poincaré Ball Operations
# ---------------------------------------------------------------------------
# All operations treat the `dim` dimension as the ball's vector dimension.
# For state S of shape (B, H, dk, dv), we use dim=-2 so each column
# (dk-dimensional) is an independent point in B_c^dk.
# ---------------------------------------------------------------------------

def _safe_norm(x, dim=-2, eps=1e-7):
    """Numerically safe norm along a dimension."""
    return x.norm(dim=dim, keepdim=True).clamp(min=eps)


def poincare_exp_map_zero(v, c, dim=-2):
    """
    Exponential map at the origin of the Poincaré ball.
    Maps a tangent vector v ∈ T_0(B) to a point on the ball.

    exp_0(v) = (1/√c) · tanh(√c · ||v||) · v/||v||

    Near origin (small ||v||): exp_0(v) ≈ v  (reduces to Euclidean)
    """
    v_float = v.float()
    sqrt_c = c.float().abs().sqrt()
    v_norm = _safe_norm(v_float, dim=dim)
    coeff = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
    return (coeff * v_float).to(v.dtype)


def poincare_log_map_zero(y, c, dim=-2):
    """
    Logarithmic map at the origin of the Poincaré ball.
    Maps a point y on the ball to a tangent vector in T_0(B).

    log_0(y) = (1/√c) · arctanh(√c · ||y||) · y/||y||

    Near origin (small ||y||): log_0(y) ≈ y  (reduces to Euclidean)
    """
    y_float = y.float()
    sqrt_c = c.float().abs().sqrt()
    y_norm = _safe_norm(y_float, dim=dim)
    atanh_arg = (sqrt_c * y_norm).clamp(max=1.0 - 1e-5)
    coeff = torch.arctanh(atanh_arg) / (sqrt_c * y_norm)
    return (coeff * y_float).to(y.dtype)


def geodesic_distance_from_origin(x, c, dim=-2):
    """
    Geodesic distance from origin in the Poincaré ball.
    d(x, 0) = (2/√c) · arctanh(√c · ||x||)
    """
    x_float = x.float()
    sqrt_c = c.float().abs().sqrt()
    x_norm = _safe_norm(x_float, dim=dim)
    return (2.0 / sqrt_c) * torch.arctanh((sqrt_c * x_norm).clamp(max=1.0 - 1e-5))


def hyperbolic_spectral_normalize(S, c, dim=-2):
    """
    HSN: Smooth radial contraction (Section 3.3).

    Ensures ||S|| < R_max/√c where R_max=0.95, preventing the
    boundary catastrophe while maintaining differentiable gradients.

    Uses tanh for smooth saturation:
      new_norm = max_r · tanh(||S|| / max_r)

    When ||S|| << max_r: output ≈ S  (near-identity)
    When ||S|| >> max_r: output ≈ max_r · direction  (clamped)
    """
    S_float = S.float()
    max_r = 0.95 / c.float().abs().sqrt()
    S_norm = _safe_norm(S_float, dim=dim)
    direction = S_float / S_norm
    new_norm = max_r * torch.tanh(S_norm / max_r)
    return (direction * new_norm).to(S.dtype)


# ---------------------------------------------------------------------------
# Chunkwise Hyperbolic Gated Delta Rule
# ---------------------------------------------------------------------------

def chunk_hyperbolic_gated_delta_rule(
    q: torch.Tensor,      # (B, H, L, dk)
    k: torch.Tensor,      # (B, H, L, dk)
    v: torch.Tensor,      # (B, H, L, dv)
    beta: torch.Tensor,   # (B, H, L)
    gk: torch.Tensor,     # (B, H, L) log-space decay
    c: torch.Tensor,      # scalar — learnable curvature
    chunk_size: int = 64,
    use_curvature_gating: bool = True,
) -> torch.Tensor:
    """
    Chunkwise Hyperbolic Gated Delta Rule.

    Same recurrence as GatedDeltaNet but with state living on the
    Poincaré ball. Per timestep:
      1. Log map: S_manifold → S_tangent  (flatten the curve)
      2. Decay in tangent space            (forget gate)
      3. Delta update in tangent space     (write gate)
      4. Exp map: S_tangent → S_manifold   (wrap back on globe)
      5. HSN: radial contraction           (stability)
    """
    B, H, L, dk = q.shape
    dv = v.shape[-1]

    # Pad to chunk boundary
    pad = (chunk_size - L % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
        gk = F.pad(gk, (0, pad))

    L_padded = q.shape[2]
    num_chunks = L_padded // chunk_size

    q = q.reshape(B, H, num_chunks, chunk_size, dk)
    k = k.reshape(B, H, num_chunks, chunk_size, dk)
    v = v.reshape(B, H, num_chunks, chunk_size, dv)
    beta = beta.reshape(B, H, num_chunks, chunk_size)
    gk = gk.reshape(B, H, num_chunks, chunk_size)

    outputs = []
    # State starts at the origin of each Poincaré ball
    S = q.new_zeros(B, H, dk, dv)

    for ci in range(num_chunks):
        q_c = q[:, :, ci]       # (B, H, C, dk)
        k_c = k[:, :, ci]       # (B, H, C, dk)
        v_c = v[:, :, ci]       # (B, H, C, dv)
        beta_c = beta[:, :, ci] # (B, H, C)
        gk_c = gk[:, :, ci]    # (B, H, C)

        o_c = q_c.new_zeros(B, H, chunk_size, dv)

        for t in range(chunk_size):
            k_t = k_c[:, :, t]       # (B, H, dk)
            v_t = v_c[:, :, t]       # (B, H, dv)
            b_t = beta_c[:, :, t]    # (B, H)
            g_t = gk_c[:, :, t]      # (B, H) log-space decay

            # --- HYPERBOLIC STATE UPDATE ---

            # 1. Compute delta correction using current manifold state
            Sk = torch.einsum('bhde,bhe->bhd', S.transpose(-1, -2), k_t)
            delta = v_t - Sk  # (B, H, dv)

            # 2. Curvature-Gated Erasure (Section 4):
            #    Reduce write strength for deep memories (far from origin)
            if use_curvature_gating:
                geo_dist = geodesic_distance_from_origin(S, c, dim=-2)
                avg_dist = geo_dist.mean(dim=(-1, -2))  # (B, H)
                protection = torch.sigmoid(2.0 - avg_dist)
                b_t = b_t * protection.to(b_t.dtype)

            # 3. Build update tensor: β_t · k_t ⊗ δ_t
            update = b_t.unsqueeze(-1).unsqueeze(-1) * torch.einsum(
                'bhe,bhd->bhed', k_t, delta
            )

            # 4. Log map: project state to tangent space at origin
            S_tan = poincare_log_map_zero(S, c, dim=-2)

            # 5. Decay + update in tangent space
            decay = g_t.exp().unsqueeze(-1).unsqueeze(-1)
            S_tan = S_tan * decay + update

            # 6. Exp map: wrap back onto manifold
            S = poincare_exp_map_zero(S_tan, c, dim=-2)

            # 7. HSN: radial contraction for stability
            S = hyperbolic_spectral_normalize(S, c, dim=-2)

            # --- OUTPUT ---
            o_c[:, :, t] = torch.einsum('bhe,bhed->bhd', q_c[:, :, t], S)

        outputs.append(o_c)

    o = torch.cat(outputs, dim=2)
    return o[:, :, :L]


# ---------------------------------------------------------------------------
# Hyperbolic Gated DeltaNet Attention Module
# ---------------------------------------------------------------------------

class HyperbolicGatedDeltaNet(nn.Module):
    """
    HGDN attention layer.

    Identical projections/convolutions to GatedDeltaNet, but the
    recurrent state lives on a product of Poincaré balls with
    learnable curvature.
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        conv_size: int = 4,
        chunk_size: int = 64,
        init_curvature: float = 1.0,
        use_curvature_gating: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.chunk_size = chunk_size
        self.use_curvature_gating = use_curvature_gating

        self.key_dim = int(d_model * expand_k)
        self.value_dim = int(d_model * expand_v)
        self.head_qk_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        assert self.key_dim % num_heads == 0
        assert self.value_dim % num_heads == 0

        # Projections (same as GatedDeltaNet)
        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, d_model, bias=False)

        # Short causal convolutions
        self.q_conv = ShortConv1d(self.key_dim, conv_size, activation=True)
        self.k_conv = ShortConv1d(self.key_dim, conv_size, activation=True)
        self.v_conv = ShortConv1d(self.value_dim, conv_size, activation=True)

        # Gate projections
        self.gk_proj = nn.Linear(d_model, num_heads, bias=False)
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

        # === HGDN-specific: Learnable Curvature (Section 4) ===
        # Stored as log(c) to ensure c > 0 always.
        # c=1.0 is a reasonable starting curvature.
        self.log_curvature = nn.Parameter(
            torch.tensor(math.log(init_curvature), dtype=torch.float32)
        )
        self.log_curvature._no_weight_decay = True

        # Output normalization + gate
        self.o_norm = RMSNorm(self.head_v_dim)

    @property
    def curvature(self):
        """Learnable curvature, clamped to [0.01, 10.0] for stability."""
        return self.log_curvature.exp().clamp(min=0.01, max=10.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape

        # Project + short convolutions
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = self.v_conv(self.v_proj(x))

        # Multi-head reshape: (B, L, H*d) -> (B, H, L, d)
        q = q.reshape(B, L, self.num_heads, self.head_qk_dim).transpose(1, 2)
        k = k.reshape(B, L, self.num_heads, self.head_qk_dim).transpose(1, 2)
        v = v.reshape(B, L, self.num_heads, self.head_v_dim).transpose(1, 2)

        # L2 normalize Q, K
        q = l2_norm(q).to(v.dtype)
        k = l2_norm(k).to(v.dtype)

        # Mamba-style gating
        gk = self.gk_proj(x).float()
        gk = -self.A_log.float().exp() * F.softplus(gk + self.dt_bias)
        gk = gk.transpose(1, 2)

        # Beta (write strength)
        beta = self.b_proj(x).float().sigmoid().transpose(1, 2)

        # Hyperbolic delta rule
        o = chunk_hyperbolic_gated_delta_rule(
            q, k, v, beta, gk,
            c=self.curvature,
            chunk_size=self.chunk_size,
            use_curvature_gating=self.use_curvature_gating,
        )

        # Output gating: RMSNorm + SiLU
        o = o.transpose(1, 2)  # (B, L, H, dv)
        g = self.g_proj(x).reshape(B, L, self.num_heads, self.head_v_dim)
        o = self.o_norm(o) * F.silu(g)
        o = o.reshape(B, L, self.value_dim)

        return self.o_proj(o)


# ---------------------------------------------------------------------------
# HGDN Transformer Block
# ---------------------------------------------------------------------------

class HyperbolicGatedDeltaNetBlock(nn.Module):
    """Transformer block with HGDN attention + feed-forward."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        conv_size: int = 4,
        chunk_size: int = 64,
        init_curvature: float = 1.0,
        use_curvature_gating: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        from .components import SquaredReLUFeedForward

        self.attn = HyperbolicGatedDeltaNet(
            d_model=d_model,
            num_heads=num_heads,
            expand_k=expand_k,
            expand_v=expand_v,
            conv_size=conv_size,
            chunk_size=chunk_size,
            init_curvature=init_curvature,
            use_curvature_gating=use_curvature_gating,
        )
        self.ff = SquaredReLUFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x
