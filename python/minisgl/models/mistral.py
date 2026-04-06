from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from minisgl.squeeze import collect_hidden_cosine, has_squeeze_profiling_reqs
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .utils import GatedMLP as MistralMLP
from .utils import RopeAttn as MistralAttn

if TYPE_CHECKING:
    from .config import ModelConfig


class MistralDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = MistralAttn(config, layer_id)
        self.mlp = MistralMLP(config)
        self.input_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class MistralModel(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [MistralDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        batch = get_global_ctx().batch
        smartcacher_runtime = batch.smartcacher_runtime
        prefetch_enabled = (
            batch.is_decode
            and smartcacher_runtime is not None
            and smartcacher_runtime.enable
            and smartcacher_runtime.effective_prefetch_enable
        )
        collect_squeeze_trace = batch.is_prefill and has_squeeze_profiling_reqs(batch)
        history: list[torch.Tensor] = []
        for layer_id, layer in enumerate(self.layers.op_list):
            if prefetch_enabled and smartcacher_runtime is not None:
                batch.smartcacher_hidden_history = history[: smartcacher_runtime.history_layers]
            x_before = x
            x, residual = layer.forward(x, residual)
            if collect_squeeze_trace:
                collect_hidden_cosine(batch, layer_id, x_before, x)
            if prefetch_enabled and smartcacher_runtime is not None:
                history.insert(0, x.detach())
                if len(history) > smartcacher_runtime.history_layers:
                    history.pop()
        return self.norm.forward(x, residual)[0]


class MistralForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = MistralModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        ids = get_global_ctx().batch.input_ids
        output = self.model.forward(ids)
        logits = self.lm_head.forward(output)
        return logits


__all__ = ["MistralForCausalLM"]
