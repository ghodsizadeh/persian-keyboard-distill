"""Transformer parameter & memory footprint calculator for the ~30MB mobile budget.

Key lesson:
For tiny on-device models, the embedding table (vocab_size * d_model) can easily
dominate the entire model size! This module breaks down embedding vs. transformer
block parameters so we can design a model that genuinely fits in ~30MB.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    d_ff: int
    n_heads: int
    n_kv_heads: int | None = None
    tie_embeddings: bool = True
    swiglu: bool = True  # Modern LLaMA/Qwen/Gemma FFN has 3 projections instead of 2


@dataclass(frozen=True)
class BudgetBreakdown:
    name: str
    embedding_params: int
    transformer_params: int
    total_params: int
    fp16_mb: float
    int8_mb: float
    int4_mb: float
    embedding_share_pct: float


def estimate_budget(spec: ModelSpec) -> BudgetBreakdown:
    """Estimate parameter counts and storage footprints for a decoder-only Transformer."""
    kv_heads = spec.n_kv_heads or spec.n_heads
    head_dim = spec.d_model // spec.n_heads

    # Token embedding (+ lm_head if untied)
    embed_params = spec.vocab_size * spec.d_model
    if not spec.tie_embeddings:
        embed_params *= 2

    # Per-layer attention: Q + K + V + O projections
    q_proj = spec.d_model * (spec.n_heads * head_dim)
    k_proj = spec.d_model * (kv_heads * head_dim)
    v_proj = spec.d_model * (kv_heads * head_dim)
    o_proj = (spec.n_heads * head_dim) * spec.d_model
    attn_params = q_proj + k_proj + v_proj + o_proj

    # Per-layer FFN: SwiGLU uses gate, up, down (3 matrices); standard uses 2
    ffn_matrices = 3 if spec.swiglu else 2
    ffn_params = ffn_matrices * spec.d_model * spec.d_ff

    # Norms (RMSNorm: 2 per layer + 1 final)
    norm_params = 2 * spec.d_model

    transformer_params = spec.n_layers * (attn_params + ffn_params + norm_params) + spec.d_model
    total_params = embed_params + transformer_params

    mb = 1024 * 1024
    return BudgetBreakdown(
        name=spec.name,
        embedding_params=embed_params,
        transformer_params=transformer_params,
        total_params=total_params,
        fp16_mb=(total_params * 2) / mb,
        int8_mb=(total_params * 1) / mb,
        int4_mb=(total_params * 0.55) / mb,  # ~0.5 bytes/param + quantization scales overhead
        embedding_share_pct=(embed_params / total_params) * 100.0,
    )


def format_budget_table(specs: list[ModelSpec]) -> str:
    """Format a comparison table of candidate architectures."""
    header = (
        f"{'Architecture':<34} | {'Params':>8} | {'Embed%':>6} | "
        f"{'FP16':>7} | {'INT8':>7} | {'INT4':>7}"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for spec in specs:
        b = estimate_budget(spec)
        params_m = b.total_params / 1e6
        rows.append(
            f"{b.name:<34} | {params_m:6.1f}M | {b.embedding_share_pct:5.1f}% | "
            f"{b.fp16_mb:5.1f}MB | {b.int8_mb:5.1f}MB | {b.int4_mb:5.1f}MB"
        )
    return "\n".join(rows)
