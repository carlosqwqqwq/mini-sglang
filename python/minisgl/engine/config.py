from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, List, Literal

import torch
from minisgl.distributed import DistributedInfo
from minisgl.utils import cached_load_hf_config

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    moe_backend: str = "auto"
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    num_page_override: int | None = None  # if not None, will override the number of pages
    squeeze_enable: bool = False
    squeeze_policy: Literal["auto", "sliding_window", "sink_recent"] = "auto"
    squeeze_importance_method: Literal["hidden_cosine"] = "hidden_cosine"
    squeeze_cluster_count: int = 3
    squeeze_init_budget_ratio: float = 1.0
    squeeze_class3_budget_ratio: float = 1.0
    squeeze_sink_size: int = 4
    squeeze_budget_ref_tokens: int | None = None
    smartcacher_enable: bool = False
    smartcacher_budget_ratio: float = 0.5
    smartcacher_min_budget_ratio: float = 0.3
    smartcacher_max_budget_ratio: float = 1.0
    smartcacher_window_size: int = 32
    smartcacher_sink_size: int = 4
    smartcacher_static_block_size: int = 32
    smartcacher_importance_method: Literal["qk_cosine"] = "qk_cosine"
    smartcacher_importance_smoothing: float = 0.0
    smartcacher_prefetch_enable: bool = False
    smartcacher_history_layers: int = 1
    smartcacher_fusion_method: Literal[
        "weighted_sum", "attention_fusion", "concatenation", "simple_average"
    ] = "weighted_sum"
    smartcacher_base_alpha: float = 0.5
    smartcacher_alpha_scale: float = 5.0
    smartcacher_partial_weight_dir: str | None = None
    smartcacher_skewing_matrix_path: str | None = None
    smartcacher_partial_weight_ratio: float = 0.2
    smartcacher_prefetch_missing_artifacts: Literal["error", "disable"] = "error"
    smartcacher_budget_quant_steps: int = 4
    benchmark_mode: bool = False

    @cached_property
    def hf_config(self):
        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        from minisgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def distributed_addr(self) -> str:
        return "tcp://127.0.0.1:2333"
