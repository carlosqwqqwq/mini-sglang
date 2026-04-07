"""OPT model implementation for mini-sglang.

Key differences from Llama:
- LayerNorm instead of RMSNorm
- ReLU activation (non-gated MLP with fc1/fc2 directly on decoder layer)
- Learned absolute position embeddings instead of RoPE
- Standard MHA (no GQA)
- Bias in attention projections and LayerNorm
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.layers import (
    AttentionLayer,
    BaseOP,
    OPList,
    ParallelLMHead,
    VocabParallelEmbedding,
    LayerNorm,
    LinearColParallelMerged,
    LinearOProj,
    LinearRowParallel,
    LinearQKVMerged,
)
from minisgl.squeeze import collect_hidden_cosine, has_squeeze_profiling_reqs
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel

if TYPE_CHECKING:
    from .config import ModelConfig


class OPTAttention(BaseOP):
    """OPT attention: QKV projection (with bias) → attention (no RoPE) → output projection."""

    def __init__(self, config: ModelConfig, layer_id: int):
        head_dim = config.head_dim
        self.qkv_proj = LinearQKVMerged(
            hidden_size=config.hidden_size,
            head_dim=head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            has_bias=True,
        )
        # OPT does not use RoPE — pass rotary_config=None
        self.attn = AttentionLayer(
            layer_id=layer_id,
            head_dim=head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            rotary_config=None,
        )
        self.out_proj = LinearOProj(
            input_size=head_dim * config.num_qo_heads,
            output_size=config.hidden_size,
            has_bias=True,
        )

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj.forward(x)
        del x
        o = self.attn.forward(qkv)
        return self.out_proj.forward(o)


class OPTDecoderLayer(BaseOP):
    """OPT decoder layer with fc1/fc2 directly on the layer (matching HuggingFace weight names)."""

    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = OPTAttention(config, layer_id)
        # MLP layers directly on decoder layer (no MLP sub-module)
        self.fc1 = LinearColParallelMerged(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size],
            has_bias=True,
        )
        self.fc2 = LinearRowParallel(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            has_bias=True,
        )
        self.self_attn_layer_norm = LayerNorm(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.final_layer_norm = LayerNorm(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        _external_residual: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, None]:
        # OPT manages residuals internally per sub-block (no fused norm).
        # _external_residual is accepted for API compatibility but ignored.
        # Self Attention sub-block
        residual = x
        x = self.self_attn_layer_norm.forward(x)
        x = self.self_attn.forward(x)
        x = residual + x

        # Fully Connected sub-block
        residual = x
        x = self.final_layer_norm.forward(x)
        x = self.fc1.forward(x)
        x = F.relu(x)
        x = self.fc2.forward(x)
        x = residual + x
        return x, None


class OPTLearnedPositionEmbedding(BaseOP):
    """Learned absolute position embeddings (OPT uses this instead of RoPE)."""

    def __init__(self, max_position: int, hidden_size: int):
        self.weight = torch.empty(max_position, hidden_size)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.weight[positions]


class OPTModel(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        # OPT uses offset=2 for position embeddings, so the table has
        # max_position_embeddings + 2 rows (e.g. 2050 for max_pos=2048).
        self.embed_positions = OPTLearnedPositionEmbedding(
            max_position=config.rotary_config.max_position + 2,
            hidden_size=config.hidden_size,
        )
        self.layers = OPList(
            [OPTDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.final_layer_norm = LayerNorm(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        x = self.embed_tokens.forward(input_ids)
        positions = ctx.batch.positions
        # OPT uses offset=2: position i maps to embedding index i+2
        pos_embeds = self.embed_positions.forward(positions + 2)
        x = x + pos_embeds

        batch = ctx.batch
        smartcacher_runtime = batch.smartcacher_runtime
        prefetch_enabled = (
            batch.is_decode
            and smartcacher_runtime is not None
            and smartcacher_runtime.enable
            and smartcacher_runtime.effective_prefetch_enable
        )
        collect_squeeze = batch.is_prefill and has_squeeze_profiling_reqs(batch)
        history: list[torch.Tensor] = []

        residual: torch.Tensor | None = None
        for layer_id, layer in enumerate(self.layers.op_list):
            if prefetch_enabled and smartcacher_runtime is not None:
                batch.smartcacher_hidden_history = history[: smartcacher_runtime.history_layers]
            x_before = x
            x, residual = layer.forward(x, residual)
            if collect_squeeze:
                collect_hidden_cosine(batch, layer_id, x_before, x)
            if prefetch_enabled and smartcacher_runtime is not None:
                history.insert(0, x.detach())
                if len(history) > smartcacher_runtime.history_layers:
                    history.pop()

        # Final layer norm — x is already fully residualized
        x = self.final_layer_norm.forward(x)
        return x


class OPTForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = OPTModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits


__all__ = ["OPTForCausalLM"]
