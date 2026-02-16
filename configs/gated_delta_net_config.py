"""
Configuration for the Gated DeltaNet LLM baseline.

Matched to the same ~88M parameter budget as the standard Transformer baseline
(LLMConfig), so that comparisons are fair.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class GatedDeltaNetConfig:
    # Model architecture
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 18
    d_ff: int = 2048

    # GatedDeltaNet-specific
    expand_k: float = 1.0   # key dimension multiplier
    expand_v: float = 1.0   # value dimension multiplier
    conv_size: int = 4       # short convolution kernel size
    chunk_size: int = 64     # chunk size for chunkwise attention
    use_checkpointing: bool = True

    # Data params
    max_seq_len: int = 2048
    vocab_size: int = 49152

    # Base Training Defaults
    compile_model: bool = False  # recurrence is too slow to compile without fused kernels
    batch_size: int = 4
    gradient_accumulation_steps: int = 2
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

    # Not used by GatedDeltaNet but kept for trainer compatibility
    n_kv_heads: int = 8  # not actually used (no GQA in delta-rule models)

    def __post_init__(self):
        self.d_k = self.d_model // self.n_heads
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
