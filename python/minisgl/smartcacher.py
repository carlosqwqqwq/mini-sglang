from __future__ import annotations

import math
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Literal, Sequence, Tuple

import torch
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from minisgl.core import Batch, Req


logger = init_logger(__name__)

# Module-level arange cache: device -> long tensor [0, 1, ..., max_cached_len-1]
# Grows as needed. Used to avoid torch.arange() GPU kernel launches in hot paths.
_arange_cache: Dict[torch.device, torch.Tensor] = {}


def _cached_arange(length: int, device: torch.device) -> torch.Tensor:
    """Return arange(length) on device, reusing a cached buffer when possible."""
    if length <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    cached = _arange_cache.get(device)
    if cached is None or len(cached) < length:
        new_len = max(length, len(cached) * 2 if cached is not None else length)
        cached = torch.arange(new_len, device=device, dtype=torch.long)
        _arange_cache[device] = cached
    return cached[:length]

SmartCacherImportanceMethod = Literal["qk_cosine"]
SmartCacherFusionMethod = Literal[
    "weighted_sum",
    "attention_fusion",
    "concatenation",
    "simple_average",
]
SmartCacherStatus = Literal["profiling", "ready", "disabled"]
SmartCacherTraceStat = Tuple[float, float, int]
SmartCacherTraceMap = Dict[int, Dict[int, SmartCacherTraceStat]]
SmartCacherBlockTraceStat = Tuple[float, int]
SmartCacherBlockTrace = Dict[int, Dict[int, SmartCacherBlockTraceStat]]
SmartCacherBlockTraceMap = Dict[int, SmartCacherBlockTrace]


@dataclass(frozen=True)
class SmartCacherLayerProfile:
    layer_id: int
    mean_qk_cosine: float
    qk_std: float
    normalized_similarity: float
    normalized_variance: float
    importance_score: float
    budget_ratio: float = 0.0
    budget_tokens: int = 0
    alpha: float = 0.0


@dataclass
class SmartCacherRuntimeConfig:
    enable: bool = False
    budget_ratio: float = 0.5
    min_budget_ratio: float = 0.3
    max_budget_ratio: float = 1.0
    budget_quant_steps: int = 4
    window_size: int = 32
    sink_size: int = 4
    static_block_size: int = 32
    importance_method: SmartCacherImportanceMethod = "qk_cosine"
    importance_smoothing: float = 0.0
    prefetch_enable: bool = False
    history_layers: int = 1
    fusion_method: SmartCacherFusionMethod = "weighted_sum"
    base_alpha: float = 0.5
    alpha_scale: float = 5.0
    partial_weight_dir: str | None = None
    skewing_matrix_path: str | None = None
    partial_weight_ratio: float = 0.2
    prefetch_missing_artifacts: Literal["error", "disable"] = "error"
    num_layers: int = 0
    model_type: str = "llama"
    effective_prefetch_enable: bool = field(default=False, init=False)
    _partial_weight_cache: Dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _skewing_source: object | None = field(default=None, init=False, repr=False)

    def finalize_runtime(self) -> None:
        self.effective_prefetch_enable = self.enable and self.prefetch_enable
        if not self.effective_prefetch_enable:
            return

        missing: List[str] = []
        if self.partial_weight_dir is None:
            missing.append("smartcacher_partial_weight_dir")
        else:
            weight_dir = Path(self.partial_weight_dir)
            if not weight_dir.is_dir():
                missing.append(f"partial weight dir not found: {weight_dir}")
            else:
                for layer_id in range(self.num_layers):
                    if not self._weight_path(layer_id).is_file():
                        missing.append(str(self._weight_path(layer_id)))

        if self.skewing_matrix_path is not None and not Path(self.skewing_matrix_path).is_file():
            missing.append(f"skewing matrix not found: {self.skewing_matrix_path}")

        if missing:
            msg = (
                "SmartCacher prefetch artifacts are incomplete: "
                + ", ".join(missing[:4])
                + (" ..." if len(missing) > 4 else "")
            )
            if self.prefetch_missing_artifacts == "error":
                raise ValueError(msg)
            self.effective_prefetch_enable = False
            logger.warning("%s. Prefetch is disabled and static SmartCacher stays enabled.", msg)

    def _weight_path(self, layer_id: int) -> Path:
        assert self.partial_weight_dir is not None
        return Path(self.partial_weight_dir) / f"partial_weight_q_{layer_id}.pt"

    def get_partial_weight(
        self,
        layer_id: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not self.effective_prefetch_enable or self.partial_weight_dir is None:
            return None
        tensor = self._partial_weight_cache.get(layer_id)
        if tensor is None:
            tensor = torch.load(self._weight_path(layer_id), map_location="cpu")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Unexpected partial weight type at layer {layer_id}: {type(tensor)}")
            self._partial_weight_cache[layer_id] = tensor
        return tensor.to(device=device, dtype=dtype)

    def get_skewing_matrix(
        self,
        layer_id: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not self.effective_prefetch_enable or self.skewing_matrix_path is None:
            return None
        if self._skewing_source is None:
            self._skewing_source = torch.load(self.skewing_matrix_path, map_location="cpu")

        source = self._skewing_source
        tensor: torch.Tensor | None
        if isinstance(source, torch.Tensor):
            tensor = source[layer_id] if source.dim() >= 3 else source
        elif isinstance(source, (list, tuple)):
            tensor = source[layer_id]
        elif isinstance(source, dict):
            tensor = source.get(layer_id)
            if tensor is None:
                tensor = source.get(str(layer_id))
        else:
            raise TypeError(f"Unexpected skewing matrix type: {type(source)}")
        if tensor is None:
            return None
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Unexpected skewing matrix entry type: {type(tensor)}")
        return tensor.to(device=device, dtype=dtype)


@dataclass
class SmartCacherRequestState:
    enabled: bool
    status: SmartCacherStatus
    importance_method: SmartCacherImportanceMethod
    budget_ratio: float
    min_budget_ratio: float
    max_budget_ratio: float
    window_size: int
    sink_size: int
    static_block_size: int
    importance_smoothing: float
    prefetch_enable: bool
    history_layers: int
    fusion_method: SmartCacherFusionMethod
    base_alpha: float
    alpha_scale: float
    prompt_len: int
    num_layers: int
    budget_quant_steps: int
    qk_cosine_sums: List[float]
    qk_cosine_sq_sums: List[float]
    token_counts: List[int]
    block_cosine_sums: List[Dict[int, float]]
    block_token_counts: List[Dict[int, int]]
    layer_budget_tokens: List[int] | None = None
    normalized_similarity: List[float] | None = None
    alpha_values: List[float] | None = None
    layer_profiles: List[SmartCacherLayerProfile] | None = None
    layer_static_prompt_positions: List[List[int]] | None = None
    # Cache for select_static_positions: (plan_fingerprint, seq_len) -> tensor
    _static_pos_cache: Dict[Tuple[int, int], torch.Tensor] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def create(
        cls, config: SmartCacherRuntimeConfig, prompt_len: int
    ) -> SmartCacherRequestState:
        enabled = bool(config.enable)
        return cls(
            enabled=enabled,
            status="profiling" if enabled else "disabled",
            importance_method=config.importance_method,
            budget_ratio=config.budget_ratio,
            min_budget_ratio=config.min_budget_ratio,
            max_budget_ratio=config.max_budget_ratio,
            window_size=config.window_size,
            sink_size=config.sink_size,
            static_block_size=config.static_block_size,
            importance_smoothing=config.importance_smoothing,
            prefetch_enable=config.effective_prefetch_enable,
            history_layers=config.history_layers,
            fusion_method=config.fusion_method,
            base_alpha=config.base_alpha,
            alpha_scale=config.alpha_scale,
            prompt_len=prompt_len,
            num_layers=config.num_layers,
            budget_quant_steps=config.budget_quant_steps,
            qk_cosine_sums=[0.0 for _ in range(config.num_layers)],
            qk_cosine_sq_sums=[0.0 for _ in range(config.num_layers)],
            token_counts=[0 for _ in range(config.num_layers)],
            block_cosine_sums=[{} for _ in range(config.num_layers)],
            block_token_counts=[{} for _ in range(config.num_layers)],
        )

    def merge_trace(
        self,
        trace: Dict[int, SmartCacherTraceStat] | None,
        block_trace: SmartCacherBlockTrace | None = None,
    ) -> None:
        if not self.enabled or self.status != "profiling" or not trace:
            trace = {}
        for layer_id, stats in trace.items():
            if len(stats) == 2:
                score_sum, token_count = stats
                score_sq_sum = 0.0
            else:
                score_sum, score_sq_sum, token_count = stats
            self.qk_cosine_sums[layer_id] += score_sum
            self.qk_cosine_sq_sums[layer_id] += score_sq_sum
            self.token_counts[layer_id] += token_count
        if not block_trace:
            return
        for layer_id, layer_blocks in block_trace.items():
            layer_sum_map = self.block_cosine_sums[layer_id]
            layer_count_map = self.block_token_counts[layer_id]
            for block_id, (score_sum, token_count) in layer_blocks.items():
                layer_sum_map[block_id] = layer_sum_map.get(block_id, 0.0) + score_sum
                layer_count_map[block_id] = layer_count_map.get(block_id, 0) + token_count

    def finalize(self) -> None:
        if not self.enabled or self.status != "profiling":
            return
        if self.importance_method != "qk_cosine":
            raise ValueError(
                f"Unsupported smartcacher importance method: {self.importance_method}"
            )

        profiles = _build_layer_profiles(
            self.qk_cosine_sums,
            self.qk_cosine_sq_sums,
            self.token_counts,
            self.importance_smoothing,
        )
        projected = _plan_budget_ratios(
            profiles,
            target_mean=self.budget_ratio,
            lower=self.min_budget_ratio,
            upper=self.max_budget_ratio,
        )
        # Guard against NaN/Inf ratios (can arise from attention kernel
        # returning invalid similarity scores on edge-case inputs).
        projected = [
            self.budget_ratio if not math.isfinite(r) else r
            for r in projected
        ]
        min_window = _resolve_min_budget(self.prompt_len, self.sink_size, self.window_size)
        layer_budget_tokens = [
            min(
                self.prompt_len,
                max(min_window, int(round(ratio * self.prompt_len))),
            )
            for ratio in projected
        ]
        # Quantize budgets to reduce unique plan() calls in FlashInfer
        if self.budget_quant_steps > 0:
            layer_budget_tokens = _quantize_budgets(
                layer_budget_tokens, self.budget_quant_steps
            )
        finalized_profiles: List[SmartCacherLayerProfile] = []
        for profile, budget_tokens in zip(profiles, layer_budget_tokens):
            budget_ratio = budget_tokens / self.prompt_len if self.prompt_len > 0 else 0.0
            alpha = self.base_alpha + profile.importance_score * self.alpha_scale
            finalized_profiles.append(
                SmartCacherLayerProfile(
                    layer_id=profile.layer_id,
                    mean_qk_cosine=profile.mean_qk_cosine,
                    qk_std=profile.qk_std,
                    normalized_similarity=profile.normalized_similarity,
                    normalized_variance=profile.normalized_variance,
                    importance_score=profile.importance_score,
                    budget_ratio=budget_ratio,
                    budget_tokens=budget_tokens,
                    alpha=alpha,
                )
            )
        self.layer_profiles = finalized_profiles
        self.layer_budget_tokens = [profile.budget_tokens for profile in finalized_profiles]
        self.layer_static_prompt_positions = _plan_static_prompt_positions(
            block_cosine_sums=self.block_cosine_sums,
            block_token_counts=self.block_token_counts,
            layer_budget_tokens=self.layer_budget_tokens,
            prompt_len=self.prompt_len,
            sink_size=self.sink_size,
            window_size=self.window_size,
            block_size=self.static_block_size,
        )
        self.normalized_similarity = [
            profile.normalized_similarity for profile in finalized_profiles
        ]
        self.alpha_values = [profile.alpha for profile in finalized_profiles]
        self.status = "ready"

    def select_static_positions(self, layer_id: int, seq_len: int, device: torch.device) -> torch.Tensor:
        if (
            not self.enabled
            or self.status != "ready"
            or self.layer_budget_tokens is None
            or not (0 <= layer_id < len(self.layer_budget_tokens))
        ):
            return _cached_arange(seq_len, device)
        budget = self.layer_budget_tokens[layer_id]
        static_prompt_positions = None
        plan_key = -(budget + 1)
        if self.layer_static_prompt_positions is not None and 0 <= layer_id < len(self.layer_static_prompt_positions):
            static_prompt_positions = self.layer_static_prompt_positions[layer_id]
            plan_key = layer_id
        cache_key = (plan_key, seq_len)
        cached = self._static_pos_cache.get(cache_key)
        if cached is not None and cached.device == device:
            return cached
        result = select_static_positions(
            budget_tokens=budget,
            seq_len=seq_len,
            sink_size=self.sink_size,
            window_size=self.window_size,
            prompt_len=self.prompt_len,
            static_prompt_positions=static_prompt_positions,
            device=device,
        )
        self._static_pos_cache[cache_key] = result
        return result

    def always_keep_positions(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return select_always_keep_positions(
            seq_len=seq_len,
            sink_size=self.sink_size,
            window_size=self.window_size,
            device=device,
        )

    def alpha_for_layer(self, layer_id: int) -> float:
        if self.alpha_values is None or not (0 <= layer_id < len(self.alpha_values)):
            return self.base_alpha
        return self.alpha_values[layer_id]

    def budget_for_layer(self, layer_id: int) -> int | None:
        if self.layer_budget_tokens is None or not (0 <= layer_id < len(self.layer_budget_tokens)):
            return None
        return self.layer_budget_tokens[layer_id]

    def get_budget_summary(self) -> List[Dict]:
        """Return per-layer importance and budget allocation summary."""
        if not self.enabled or self.layer_profiles is None:
            return []
        result = []
        for profile in self.layer_profiles:
            result.append({
                "layer_idx": profile.layer_id,
                "budget_tokens": profile.budget_tokens,
                "total_tokens": self.prompt_len,
                "ratio": round(profile.budget_ratio, 4),
                "mean_qk_cosine": round(profile.mean_qk_cosine, 6),
                "qk_std": round(profile.qk_std, 6),
                "normalized_similarity": round(profile.normalized_similarity, 6),
                "normalized_variance": round(profile.normalized_variance, 6),
                "importance_score": round(profile.importance_score, 6),
                "alpha": round(profile.alpha, 6),
                "static_prompt_tokens": len(self.layer_static_prompt_positions[profile.layer_id])
                if self.layer_static_prompt_positions is not None
                else 0,
            })
        return result


def collect_qk_cosine(
    batch: Batch, layer_id: int, q_before_rope: torch.Tensor, k_before_rope: torch.Tensor
) -> None:
    if not batch.is_prefill:
        return

    # Fast path: skip expensive GPU ops if no request is profiling
    has_profiling = any(
        req.smartcacher_state is not None
        and req.smartcacher_state.enabled
        and req.smartcacher_state.status == "profiling"
        for req in batch.reqs
    )
    if not has_profiling:
        return

    trace: SmartCacherTraceMap = batch.smartcacher_trace or {}
    block_trace: SmartCacherBlockTraceMap = batch.smartcacher_block_trace or {}
    q_flat, k_flat = _flatten_pair(q_before_rope, k_before_rope)
    offset = 0
    for req in batch.reqs:
        next_offset = offset + req.extend_len
        state = req.smartcacher_state
        if state is not None and state.enabled and state.status == "profiling" and req.extend_len > 0:
            cosine = torch.nn.functional.cosine_similarity(
                q_flat[offset:next_offset],
                k_flat[offset:next_offset],
                dim=-1,
            )
            req_trace = trace.setdefault(req.uid, {})
            prev_sum, prev_sq_sum, prev_count = req_trace.get(layer_id, (0.0, 0.0, 0))
            req_trace[layer_id] = (
                prev_sum + float(cosine.sum().item()),
                prev_sq_sum + float(cosine.square().sum().item()),
                prev_count + int(cosine.numel()),
            )
            batch_positions = getattr(batch, "positions", None)
            if batch_positions is not None and state.static_block_size > 0:
                req_positions = batch_positions[offset:next_offset].to(torch.int64)
                block_ids = torch.div(req_positions, state.static_block_size, rounding_mode="floor")
                unique_blocks, inverse = torch.unique(block_ids, sorted=True, return_inverse=True)
                block_sums = torch.zeros(
                    len(unique_blocks),
                    device=cosine.device,
                    dtype=cosine.dtype,
                )
                block_sums.scatter_add_(0, inverse, cosine)
                block_counts = torch.zeros(
                    len(unique_blocks),
                    device=cosine.device,
                    dtype=torch.long,
                )
                block_counts.scatter_add_(
                    0,
                    inverse,
                    torch.ones_like(inverse, dtype=torch.long),
                )
                req_block_trace = block_trace.setdefault(req.uid, {})
                layer_blocks = req_block_trace.setdefault(layer_id, {})
                for block_id, block_sum, block_count in zip(
                    unique_blocks.tolist(),
                    block_sums.tolist(),
                    block_counts.tolist(),
                ):
                    prev_block_sum, prev_block_count = layer_blocks.get(block_id, (0.0, 0))
                    layer_blocks[block_id] = (
                        prev_block_sum + float(block_sum),
                        prev_block_count + int(block_count),
                    )
        offset = next_offset

    batch.smartcacher_trace = trace
    batch.smartcacher_block_trace = block_trace


def has_smartcacher_profiling_reqs(batch: Batch) -> bool:
    cached = getattr(batch, "_has_smartcacher_profiling_reqs", None)
    if cached is not None:
        return cached
    cached = any(
        req.smartcacher_state is not None
        and req.smartcacher_state.enabled
        and req.smartcacher_state.status == "profiling"
        for req in batch.reqs
    )
    setattr(batch, "_has_smartcacher_profiling_reqs", cached)
    return cached


def has_dynamic_smartcacher_prefetch(batch: Batch) -> bool:
    if batch.is_prefill:
        return False
    cached = getattr(batch, "_has_dynamic_smartcacher_prefetch", None)
    if cached is not None:
        return cached
    cached = any(
        req.smartcacher_state is not None
        and req.smartcacher_state.enabled
        and req.smartcacher_state.status == "ready"
        and req.smartcacher_state.prefetch_enable
        for req in batch.padded_reqs
    )
    setattr(batch, "_has_dynamic_smartcacher_prefetch", cached)
    return cached


def prepare_smartcacher_layer(batch: Batch, layer_id: int) -> None:
    runtime = batch.smartcacher_runtime
    if (
        runtime is None
        or not runtime.enable
        or not runtime.effective_prefetch_enable
        or not batch.is_decode
    ):
        return
    if layer_id in batch.smartcacher_layer_positions:
        return

    history = batch.smartcacher_hidden_history
    if not history:
        return

    from minisgl.core import get_global_ctx

    ctx = get_global_ctx()
    device = ctx.kv_cache.device
    flat_k_cache = ctx.kv_cache.k_cache(layer_id).view(-1, ctx.kv_cache.k_cache(layer_id).shape[2], ctx.kv_cache.k_cache(layer_id).shape[3])
    full_page_table = ctx.page_table
    positions: List[torch.Tensor] = []
    offset = 0
    for req in batch.padded_reqs:
        next_offset = offset + req.extend_len
        state = req.smartcacher_state
        if (
            state is None
            or not state.enabled
            or state.status != "ready"
            or req.extend_len <= 0
        ):
            positions.append(_cached_arange(req.device_len, device))
            offset = next_offset
            continue

        history_slices = [hidden[offset:next_offset] for hidden in history if hidden is not None]
        positions.append(
            select_prefetch_positions(
                req=req,
                layer_id=layer_id,
                state=state,
                runtime=runtime,
                history_slices=history_slices,
                full_page_table=full_page_table,
                flat_k_cache=flat_k_cache,
                device=device,
            )
        )
        offset = next_offset

    batch.smartcacher_layer_positions[layer_id] = positions


def build_smartcacher_visible_positions(
    batch: Batch, layer_id: int, device: torch.device
) -> List[torch.Tensor] | None:
    if batch.is_prefill:
        return None

    cached = batch.smartcacher_layer_positions.get(layer_id)
    if cached is not None:
        return cached

    has_enabled_req = False
    result: List[torch.Tensor] = []
    for req in batch.padded_reqs:
        state = req.smartcacher_state
        if state is not None and state.enabled and state.status == "ready":
            has_enabled_req = True
            result.append(state.select_static_positions(layer_id, req.device_len, device))
        else:
            result.append(_cached_arange(req.device_len, device))
    return result if has_enabled_req else None


def select_static_positions(
    budget_tokens: int,
    seq_len: int,
    sink_size: int,
    window_size: int,
    device: torch.device,
    prompt_len: int | None = None,
    static_prompt_positions: Sequence[int] | None = None,
) -> torch.Tensor:
    if seq_len <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    sink_count = min(max(sink_size, 0), seq_len)
    if sink_count >= seq_len or budget_tokens >= seq_len:
        return _cached_arange(seq_len, device)
    if static_prompt_positions:
        prompt_limit = min(prompt_len or seq_len, seq_len)
        prompt_positions = torch.tensor(
            [pos for pos in static_prompt_positions if 0 <= pos < prompt_limit],
            dtype=torch.long,
            device=device,
        )
        if prompt_positions.numel() > 0:
            prompt_positions = torch.unique(prompt_positions, sorted=True)
            remaining_quota = max(budget_tokens - int(prompt_positions.numel()), 0)
            recent_target = max(window_size, remaining_quota)
            recent_start = max(0, seq_len - recent_target)
            recent_positions = _cached_arange(seq_len, device)[recent_start:]
            return torch.cat([prompt_positions, recent_positions]).unique(sorted=True)
    recent_count = max(window_size, budget_tokens - sink_count)
    recent_count = min(max(recent_count, 0), seq_len - sink_count)
    recent_start = max(sink_count, seq_len - recent_count)
    sink_positions = _cached_arange(sink_count, device)
    recent_positions = _cached_arange(seq_len, device)[recent_start:]
    return torch.cat([sink_positions, recent_positions]).unique_consecutive()


def select_always_keep_positions(
    seq_len: int,
    sink_size: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    return select_static_positions(
        budget_tokens=min(seq_len, sink_size + window_size),
        seq_len=seq_len,
        sink_size=sink_size,
        window_size=window_size,
        prompt_len=seq_len,
        static_prompt_positions=None,
        device=device,
    )


def select_prefetch_positions(
    *,
    req: Req,
    layer_id: int,
    state: SmartCacherRequestState,
    runtime: SmartCacherRuntimeConfig,
    history_slices: Sequence[torch.Tensor],
    full_page_table: torch.Tensor,
    flat_k_cache: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    static_positions = state.select_static_positions(layer_id, req.device_len, device)
    budget_tokens = state.budget_for_layer(layer_id)
    if budget_tokens is None or budget_tokens >= req.device_len:
        return static_positions

    always_keep = state.always_keep_positions(req.device_len, device)
    remaining_quota = budget_tokens - len(always_keep)
    if remaining_quota <= 0:
        return always_keep
    if len(history_slices) < max(1, state.history_layers):
        return static_positions

    predicted_query = _predict_query(
        history_slices=history_slices[: state.history_layers],
        partial_weight_q=runtime.get_partial_weight(layer_id, device, history_slices[0].dtype),
        fusion_method=state.fusion_method,
    )
    if predicted_query is None:
        return static_positions

    cached_len = max(min(req.cached_len, req.device_len), 0)
    if cached_len <= 0:
        return always_keep
    keep_mask = torch.zeros(cached_len, dtype=torch.bool, device=device)
    keep_mask[always_keep[always_keep < cached_len]] = True
    candidate_positions = _cached_arange(cached_len, device)[~keep_mask]
    if len(candidate_positions) == 0:
        return always_keep

    cache_indices = full_page_table[req.table_idx, :cached_len]
    key_states = flat_k_cache[cache_indices]
    skewing = runtime.get_skewing_matrix(layer_id, device, predicted_query.dtype)
    token_scores = _score_prefetch_tokens_headwise(
        predicted_query=predicted_query,
        key_states=key_states,
        alpha=state.alpha_for_layer(layer_id),
        skewing_matrix=skewing,
    )
    if token_scores is None:
        token_scores = _score_prefetch_tokens_flat(
            predicted_query=predicted_query,
            key_states=key_states,
            alpha=state.alpha_for_layer(layer_id),
            skewing_matrix=skewing,
        )
    if token_scores is None:
        return static_positions

    selected_positions = _select_speculative_positions(
        candidate_positions=candidate_positions,
        token_scores=token_scores,
        quota=remaining_quota,
    )
    if len(selected_positions) < remaining_quota:
        selected_positions = _fill_prefetch_from_static(
            static_positions=static_positions,
            always_keep=always_keep,
            selected_positions=selected_positions,
            cached_len=cached_len,
            quota=remaining_quota,
            device=device,
        )

    final_positions = torch.cat([always_keep, selected_positions]).sort().values
    return torch.unique_consecutive(final_positions)


def _predict_query(
    history_slices: Sequence[torch.Tensor],
    partial_weight_q: torch.Tensor | None,
    fusion_method: SmartCacherFusionMethod,
) -> torch.Tensor | None:
    if partial_weight_q is None or len(history_slices) == 0:
        return None
    fused_hidden = _fuse_history(history_slices, partial_weight_q.shape[0], fusion_method)
    if fused_hidden is None:
        return None
    weight = partial_weight_q
    if weight.dim() != 2:
        weight = weight.view(weight.shape[0], -1)
    input_dim = fused_hidden.shape[-1]
    if weight.shape[0] < input_dim:
        fused_hidden = fused_hidden[..., : weight.shape[0]]
    elif weight.shape[0] > input_dim:
        fused_hidden = torch.nn.functional.pad(fused_hidden, (0, weight.shape[0] - input_dim))
    return torch.matmul(fused_hidden, weight)


def _fuse_history(
    history_slices: Sequence[torch.Tensor],
    target_dim: int,
    fusion_method: SmartCacherFusionMethod,
) -> torch.Tensor | None:
    if len(history_slices) == 0:
        return None
    histories = [hidden.float() for hidden in history_slices if hidden is not None]
    if len(histories) == 0:
        return None
    if fusion_method == "simple_average":
        fused = torch.stack(histories, dim=0).mean(dim=0)
    elif fusion_method == "weighted_sum":
        weights = torch.arange(len(histories), 0, -1, device=histories[0].device, dtype=histories[0].dtype)
        weights = weights / weights.sum()
        fused = torch.zeros_like(histories[0])
        for idx, hidden in enumerate(histories):
            fused += weights[idx] * hidden
    elif fusion_method == "attention_fusion":
        stacked = torch.stack(histories, dim=0)
        query = stacked[-1]
        scores = (stacked * query.unsqueeze(0)).mean(dim=-1)
        weights = torch.softmax(scores.transpose(0, 1), dim=-1).transpose(0, 1).unsqueeze(-1)
        fused = (weights * stacked).sum(dim=0)
    else:
        fused = torch.cat(histories, dim=-1)

    if fused.shape[-1] == target_dim:
        return fused
    if fused.shape[-1] > target_dim:
        return fused[..., :target_dim]
    return torch.nn.functional.pad(fused, (0, target_dim - fused.shape[-1]))


def _apply_skewing(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    skewing_matrix: torch.Tensor | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if skewing_matrix is None:
        return query_states, key_states
    matrix = skewing_matrix.float()
    if matrix.dim() > 2:
        matrix = matrix.view(matrix.shape[-2], matrix.shape[-1])
    query_dim = query_states.shape[-1]
    key_dim = key_states.shape[-1]
    input_dim = min(matrix.shape[0], query_dim, key_dim)
    if input_dim <= 0:
        return query_states, key_states
    matrix = matrix[:input_dim]
    query_states = torch.matmul(query_states[:, :input_dim], matrix)
    key_states = torch.matmul(key_states[:, :input_dim], matrix)
    return query_states, key_states


def _score_prefetch_tokens_headwise(
    *,
    predicted_query: torch.Tensor,
    key_states: torch.Tensor,
    alpha: float,
    skewing_matrix: torch.Tensor | None,
) -> torch.Tensor | None:
    aligned = _align_headwise_prefetch_inputs(predicted_query, key_states)
    if aligned is None:
        return None
    query_states, key_states = aligned
    query_states, key_states = _apply_headwise_skewing(
        query_states, key_states, skewing_matrix
    )
    if query_states.numel() == 0 or key_states.numel() == 0:
        return None

    head_dim = query_states.shape[-1]
    if head_dim <= 0:
        return None
    query_vec = query_states.mean(dim=0)
    head_scores = torch.einsum("hd,khd->hk", query_vec, key_states) / sqrt(float(head_dim))
    if head_scores.numel() == 0:
        return None
    thresholds = head_scores.max(dim=-1, keepdim=True).values - alpha
    positive = torch.relu(head_scores - thresholds)
    if positive.numel() == 0:
        return None

    vote_scores = (positive > 0).to(positive.dtype).sum(dim=0)
    margin_scores = positive.sum(dim=0)
    token_scores = vote_scores * (head_scores.shape[0] + 1.0) + margin_scores
    if not torch.isfinite(token_scores).all():
        return None
    return token_scores


def _score_prefetch_tokens_flat(
    *,
    predicted_query: torch.Tensor,
    key_states: torch.Tensor,
    alpha: float,
    skewing_matrix: torch.Tensor | None,
) -> torch.Tensor | None:
    flat_query = predicted_query.reshape(predicted_query.shape[0], -1).float()
    flat_key = key_states.reshape(key_states.shape[0], -1).float()
    flat_query, flat_key = _apply_skewing(flat_query, flat_key, skewing_matrix)
    if flat_query.numel() == 0 or flat_key.numel() == 0:
        return None

    min_dim = min(flat_query.shape[1], flat_key.shape[1])
    if min_dim <= 0:
        return None
    query_vec = flat_query[:, :min_dim].mean(dim=0)
    scores = torch.matmul(flat_key[:, :min_dim], query_vec) / sqrt(float(min_dim))
    if scores.numel() == 0 or not torch.isfinite(scores).all():
        return None
    threshold = scores.max() - alpha
    token_scores = torch.relu(scores - threshold)
    if token_scores.numel() == 0:
        return None
    return token_scores


def _align_headwise_prefetch_inputs(
    predicted_query: torch.Tensor,
    key_states: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor] | None:
    if key_states.dim() != 3:
        return None
    cached_len, kv_heads, head_dim = key_states.shape
    if cached_len <= 0 or kv_heads <= 0 or head_dim <= 0:
        return None

    flat_query = predicted_query.reshape(predicted_query.shape[0], -1).float()
    usable_dim = (flat_query.shape[-1] // head_dim) * head_dim
    if usable_dim <= 0:
        return None
    flat_query = flat_query[:, :usable_dim]
    query_heads = usable_dim // head_dim
    if query_heads <= 0:
        return None

    query_states = flat_query.view(flat_query.shape[0], query_heads, head_dim)
    if query_heads == kv_heads:
        aligned_query = query_states
    elif query_heads % kv_heads == 0:
        group_size = query_heads // kv_heads
        aligned_query = query_states.view(
            query_states.shape[0], kv_heads, group_size, head_dim
        ).mean(dim=2)
    elif kv_heads % query_heads == 0:
        repeat_factor = kv_heads // query_heads
        aligned_query = query_states.repeat_interleave(repeat_factor, dim=1)
    else:
        return None
    return aligned_query, key_states.float()


def _apply_headwise_skewing(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    skewing_matrix: torch.Tensor | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if skewing_matrix is None:
        return query_states, key_states
    matrix = skewing_matrix.float()
    if matrix.dim() == 2:
        input_dim = min(matrix.shape[0], matrix.shape[1], query_states.shape[-1], key_states.shape[-1])
        if input_dim <= 0:
            return query_states, key_states
        matrix = matrix[:input_dim, :input_dim]
        return (
            torch.matmul(query_states[..., :input_dim], matrix),
            torch.matmul(key_states[..., :input_dim], matrix),
        )
    if matrix.dim() >= 3:
        head_count = min(matrix.shape[0], query_states.shape[1], key_states.shape[1])
        input_dim = min(matrix.shape[-2], matrix.shape[-1], query_states.shape[-1], key_states.shape[-1])
        if head_count <= 0 or input_dim <= 0:
            return query_states, key_states
        matrix = matrix[:head_count, :input_dim, :input_dim]
        query_prefix = torch.einsum(
            "qhd,hde->qhe", query_states[:, :head_count, :input_dim], matrix
        )
        key_prefix = torch.einsum(
            "khd,hde->khe", key_states[:, :head_count, :input_dim], matrix
        )
        return query_prefix, key_prefix
    return query_states, key_states


def _select_speculative_positions(
    *,
    candidate_positions: torch.Tensor,
    token_scores: torch.Tensor,
    quota: int,
) -> torch.Tensor:
    if quota <= 0 or candidate_positions.numel() == 0 or token_scores.numel() == 0:
        return candidate_positions.new_empty(0)
    candidate_scores = token_scores[candidate_positions]
    positive_mask = candidate_scores > 0
    if positive_mask.numel() == 0 or not torch.any(positive_mask):
        return candidate_positions.new_empty(0)
    selected_positions = candidate_positions[positive_mask]
    selected_scores = candidate_scores[positive_mask]
    if len(selected_positions) > quota:
        topk = torch.topk(selected_scores, k=quota).indices
        selected_positions = selected_positions[topk]
    return selected_positions.sort().values


def _fill_prefetch_from_static(
    *,
    static_positions: torch.Tensor,
    always_keep: torch.Tensor,
    selected_positions: torch.Tensor,
    cached_len: int,
    quota: int,
    device: torch.device,
) -> torch.Tensor:
    if quota <= 0 or cached_len <= 0:
        return selected_positions
    if len(selected_positions) >= quota:
        return selected_positions

    keep_mask = torch.zeros(cached_len, dtype=torch.bool, device=device)
    keep_mask[always_keep[always_keep < cached_len]] = True
    if len(selected_positions) > 0:
        keep_mask[selected_positions[selected_positions < cached_len]] = True
    fill_candidates = static_positions[static_positions < cached_len]
    if len(fill_candidates) == 0:
        return selected_positions
    fill_candidates = fill_candidates[~keep_mask[fill_candidates]]
    if len(fill_candidates) == 0:
        return selected_positions

    need = quota - len(selected_positions)
    if len(fill_candidates) > need:
        fill_candidates = fill_candidates[-need:]
    if len(selected_positions) == 0:
        return fill_candidates.sort().values
    return torch.cat([selected_positions, fill_candidates]).sort().values


def _plan_static_prompt_positions(
    *,
    block_cosine_sums: Sequence[Dict[int, float]],
    block_token_counts: Sequence[Dict[int, int]],
    layer_budget_tokens: Sequence[int],
    prompt_len: int,
    sink_size: int,
    window_size: int,
    block_size: int,
) -> List[List[int]]:
    plans: List[List[int]] = []
    for layer_id, budget_tokens in enumerate(layer_budget_tokens):
        plans.append(
            _plan_layer_static_prompt_positions(
                block_sum_map=block_cosine_sums[layer_id],
                block_count_map=block_token_counts[layer_id],
                prompt_len=prompt_len,
                budget_tokens=budget_tokens,
                sink_size=sink_size,
                window_size=window_size,
                block_size=block_size,
            )
        )
    return plans


def _plan_layer_static_prompt_positions(
    *,
    block_sum_map: Dict[int, float],
    block_count_map: Dict[int, int],
    prompt_len: int,
    budget_tokens: int,
    sink_size: int,
    window_size: int,
    block_size: int,
) -> List[int]:
    if prompt_len <= 0:
        return []
    sink_count = min(max(sink_size, 0), prompt_len)
    if sink_count >= prompt_len or budget_tokens >= prompt_len:
        return list(range(prompt_len))

    prompt_positions = list(range(sink_count))
    recent_reserve = min(max(window_size, 1), max(prompt_len - sink_count, 0))
    middle_budget = max(budget_tokens - sink_count - recent_reserve, 0)
    if middle_budget <= 0 or block_size <= 0 or not block_sum_map:
        return prompt_positions

    middle_start = sink_count
    middle_end = max(middle_start, prompt_len - recent_reserve)
    if middle_end <= middle_start:
        return prompt_positions

    block_scores: List[Tuple[float, int]] = []
    candidate_means: List[float] = []
    candidate_blocks: List[int] = []
    for block_id, score_sum in block_sum_map.items():
        count = block_count_map.get(block_id, 0)
        if count <= 0:
            continue
        block_start = block_id * block_size
        block_end = min(block_start + block_size, prompt_len)
        if block_end <= middle_start or block_start >= middle_end:
            continue
        candidate_blocks.append(block_id)
        candidate_means.append(score_sum / count)

    if not candidate_blocks:
        return prompt_positions

    normalized = _minmax_normalize(candidate_means)
    for block_id, score in zip(candidate_blocks, normalized):
        block_scores.append((1.0 - score, block_id))
    block_scores.sort(key=lambda item: (-item[0], -item[1]))

    remaining = middle_budget
    selected_middle: List[int] = []
    for _, block_id in block_scores:
        if remaining <= 0:
            break
        block_start = max(block_id * block_size, middle_start)
        block_end = min((block_id + 1) * block_size, middle_end)
        block_positions = list(range(block_start, block_end))
        if not block_positions:
            continue
        if len(block_positions) > remaining:
            block_positions = block_positions[-remaining:]
        selected_middle.extend(block_positions)
        remaining -= len(block_positions)

    if not selected_middle:
        return prompt_positions
    return sorted(set(prompt_positions + selected_middle))


def _flatten_pair(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q_flat = q.reshape(q.shape[0], -1).float()
    k_flat = k.reshape(k.shape[0], -1).float()
    min_dim = min(q_flat.shape[1], k_flat.shape[1])
    return q_flat[:, :min_dim], k_flat[:, :min_dim]


def _build_layer_profiles(
    qk_cosine_sums: Sequence[float],
    qk_cosine_sq_sums: Sequence[float],
    token_counts: Sequence[int],
    importance_smoothing: float,
) -> List[SmartCacherLayerProfile]:
    means: List[float] = []
    stds: List[float] = []
    for idx, count in enumerate(token_counts):
        if count <= 0:
            means.append(0.0)
            stds.append(0.0)
            continue
        mean = qk_cosine_sums[idx] / count
        sq_mean = qk_cosine_sq_sums[idx] / count
        # Guard against NaN from attention kernel edge cases
        if math.isnan(mean) or math.isnan(sq_mean):
            means.append(0.0)
            stds.append(0.0)
            continue
        variance = max(sq_mean - mean * mean, 0.0)
        means.append(mean)
        stds.append(sqrt(variance))

    normalized_similarity = _minmax_normalize(means)
    normalized_variance = _minmax_normalize(stds)
    profiles: List[SmartCacherLayerProfile] = []
    for layer_id in range(len(means)):
        retention_preference = 1.0 - normalized_similarity[layer_id]
        if importance_smoothing > 0:
            importance_score = (
                (1.0 - importance_smoothing) * retention_preference
                + importance_smoothing * 0.5
            )
        else:
            importance_score = retention_preference
        profiles.append(
            SmartCacherLayerProfile(
                layer_id=layer_id,
                mean_qk_cosine=means[layer_id],
                qk_std=stds[layer_id],
                normalized_similarity=normalized_similarity[layer_id],
                normalized_variance=normalized_variance[layer_id],
                importance_score=importance_score,
            )
        )
    return profiles


def _plan_budget_ratios(
    profiles: Sequence[SmartCacherLayerProfile],
    target_mean: float,
    lower: float,
    upper: float,
) -> List[float]:
    if len(profiles) == 0:
        return []
    raw_ratios = [
        lower + profile.importance_score * (upper - lower)
        for profile in profiles
    ]
    return _project_mean_with_bounds(
        raw_ratios,
        target_mean=target_mean,
        lower=lower,
        upper=upper,
    )


def _minmax_normalize(values: Sequence[float], eps: float = 1e-6) -> List[float]:
    if len(values) == 0:
        return []
    min_value = min(values)
    max_value = max(values)
    diff = max_value - min_value
    if not math.isfinite(diff) or diff < eps:
        return [0.5 for _ in values]
    return [(value - min_value) / diff for value in values]


def _project_mean_with_bounds(
    values: Sequence[float],
    target_mean: float,
    lower: float,
    upper: float,
    num_iters: int = 40,
) -> List[float]:
    if len(values) == 0:
        return []
    target_mean = min(max(target_mean, lower), upper)
    base_mean = sum(values) / len(values)
    if abs(base_mean - target_mean) <= 1e-9 and all(lower <= value <= upper for value in values):
        return list(values)
    low = lower - max(values)
    high = upper - min(values)
    projected = list(values)
    for _ in range(num_iters):
        mid = (low + high) / 2.0
        projected = [min(max(value + mid, lower), upper) for value in values]
        current_mean = sum(projected) / len(projected)
        if abs(current_mean - target_mean) <= 1e-9:
            break
        if current_mean < target_mean:
            low = mid
        else:
            high = mid
    return projected


def _resolve_min_budget(prompt_len: int, sink_size: int, window_size: int) -> int:
    if prompt_len <= 0:
        return 0
    if prompt_len <= sink_size:
        return prompt_len
    return min(prompt_len, sink_size + max(1, window_size))


def _quantize_budgets(budgets: List[int], num_steps: int) -> List[int]:
    """Quantize layer budgets into *num_steps* discrete levels.

    Layers with similar budgets are mapped to the same level, reducing the
    number of unique attention configurations (and thus wrapper.plan() calls)
    in FlashInfer during decode.
    """
    if num_steps <= 0 or len(budgets) <= 1:
        return budgets
    min_b, max_b = min(budgets), max(budgets)
    if min_b == max_b:
        return budgets
    # num_steps=1: collapse all budgets to the mean
    if num_steps == 1:
        mean_b = int(round((min_b + max_b) / 2))
        return [mean_b for _ in budgets]
    step = (max_b - min_b) / (num_steps - 1)
    if step == 0:
        return budgets
    return [int(min_b + round((b - min_b) / step) * step) for b in budgets]
