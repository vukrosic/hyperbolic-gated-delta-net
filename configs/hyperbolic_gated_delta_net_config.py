"""
Configuration for the Hyperbolic Gated DeltaNet LLM.

Same param budget as GatedDeltaNetConfig (~87M). The only extra params
are the per-layer learnable curvature scalars (negligible).
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class HyperbolicGatedDeltaNetConfig:
    # Model architecture
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 18       # matched to ~87M params (same as GDN baseline)
    d_ff: int = 2048

    # GatedDeltaNet-inherited
    expand_k: float = 1.0
    expand_v: float = 1.0
    conv_size: int = 4
    chunk_size: int = 64

    # HGDN-specific
    init_curvature: float = 1.0       # initial Poincaré ball curvature
    use_curvature_gating: bool = True  # curvature-gated erasure (Section 4)

    # Data params
    max_seq_len: int = 2048
    vocab_size: int = 49152

    # Training
    compile_model: bool = False
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    train_tokens: int = 8000000

    # Learning Rate
    muon_lr: float = 0.024
    muon_momentum: float = 0.95
    adamw_lr: float = 0.006
    warmup_ratio: float = 0.0
    schedule_type: str = "constant"

    # Evaluation
    eval_every: Optional[int] = None
    eval_steps: int = 100
    eval_milestones: Optional[Tuple[int, ...]] = None

    # Regularization
    weight_decay: float = 0.2
    dropout: float = 0.0
    grad_clip: float = 1.0
    use_amp: bool = True

    # Logging
    log_milestones: Tuple[int, ...] = (100, 500, 1000)

    # Trainer compatibility
    n_kv_heads: int = 8

    def __post_init__(self):
        self.d_k = self.d_model // self.n_heads
        assert self.d_model % self.n_heads == 0
