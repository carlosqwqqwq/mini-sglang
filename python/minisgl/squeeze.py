from __future__ import annotations

"""SqueezeAttention-style runtime helpers.

The V1 ``sink_recent`` policy reproduces the layer-wise window selection logic,
but it is not numerically identical to the original LLaMA streaming variant.
mini-sglang stores post-RoPE keys in the KV cache, so cutting the cache does not
re-apply RoPE with compressed positions.
"""

from dataclasses import dataclass
from math import floor
from typing import TYPE_CHECKING, Dict, List, Literal, Tuple

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from minisgl.core import Batch


def _cached_arange(length: int, device: torch.device) -> torch.Tensor:
    """Return arange(length) on device, delegating to smartcacher's shared cache."""
    from minisgl.smartcacher import _cached_arange as _sc_arange
    return _sc_arange(length, device)


SqueezePolicy = Literal["auto", "sliding_window", "sink_recent"]
SqueezeImportanceMethod = Literal["hidden_cosine"]
SqueezeStatus = Literal["profiling", "ready", "disabled"]
TraceMap = Dict[int, Dict[int, Tuple[float, int]]]


@dataclass(frozen=True)
class SqueezeRuntimeConfig:
    enable: bool = False
    policy: SqueezePolicy = "auto"
    importance_method: SqueezeImportanceMethod = "hidden_cosine"
    cluster_count: int = 3
    init_budget_ratio: float = 1.0
    class3_budget_ratio: float = 1.0
    sink_size: int = 4
    budget_ref_tokens: int | None = None
    num_layers: int = 0
    model_type: str = "llama"

    @property
    def resolved_policy(self) -> Literal["sliding_window", "sink_recent"]:
        if self.policy != "auto":
            return self.policy
        return "sliding_window" if self.model_type == "mistral" else "sink_recent"


@dataclass
class SqueezeRequestState:
    enabled: bool
    status: SqueezeStatus
    policy: Literal["sliding_window", "sink_recent"]
    importance_method: SqueezeImportanceMethod
    cluster_count: int
    init_budget_ratio: float
    class3_budget_ratio: float
    sink_size: int
    budget_ref_tokens: int | None
    prompt_len: int
    num_layers: int
    cosine_sums: List[float]
    token_counts: List[int]
    layer_windows: List[int] | None = None

    @classmethod
    def create(cls, config: SqueezeRuntimeConfig, prompt_len: int) -> SqueezeRequestState:
        if not config.enable:
            return cls(
                enabled=False,
                status="disabled",
                policy=config.resolved_policy,
                importance_method=config.importance_method,
                cluster_count=config.cluster_count,
                init_budget_ratio=config.init_budget_ratio,
                class3_budget_ratio=config.class3_budget_ratio,
                sink_size=config.sink_size,
                budget_ref_tokens=config.budget_ref_tokens,
                prompt_len=prompt_len,
                num_layers=config.num_layers,
                cosine_sums=[0.0 for _ in range(config.num_layers)],
                token_counts=[0 for _ in range(config.num_layers)],
                layer_windows=None,
            )
        return cls(
            enabled=True,
            status="profiling",
            policy=config.resolved_policy,
            importance_method=config.importance_method,
            cluster_count=config.cluster_count,
            init_budget_ratio=config.init_budget_ratio,
            class3_budget_ratio=config.class3_budget_ratio,
            sink_size=config.sink_size,
            budget_ref_tokens=config.budget_ref_tokens,
            prompt_len=prompt_len,
            num_layers=config.num_layers,
            cosine_sums=[0.0 for _ in range(config.num_layers)],
            token_counts=[0 for _ in range(config.num_layers)],
            layer_windows=None,
        )

    def merge_trace(self, trace: Dict[int, Tuple[float, int]] | None) -> None:
        if not self.enabled or self.status != "profiling" or not trace:
            return
        for layer_id, (cosine_sum, token_count) in trace.items():
            self.cosine_sums[layer_id] += cosine_sum
            self.token_counts[layer_id] += token_count

    def finalize(self) -> None:
        if not self.enabled or self.status != "profiling":
            return
        if self.importance_method != "hidden_cosine":
            raise ValueError(f"Unsupported squeeze importance method: {self.importance_method}")

        importance = [
            (self.cosine_sums[i] / self.token_counts[i]) if self.token_counts[i] > 0 else 0.0
            for i in range(self.num_layers)
        ]
        labels, centers = _kmeans_1d(importance, self.cluster_count)
        class3_label = max(range(len(centers)), key=lambda idx: centers[idx])
        class3_indices = [i for i, label in enumerate(labels) if label == class3_label]
        other_indices = [i for i in range(self.num_layers) if i not in class3_indices]

        if len(other_indices) == 0:
            shared_ratio = self.class3_budget_ratio
        else:
            shared_ratio = (
                self.num_layers * self.init_budget_ratio
                - len(class3_indices) * self.class3_budget_ratio
            ) / len(other_indices)
        shared_ratio = max(shared_ratio, 0.0)

        budget_ref = self.budget_ref_tokens or self.prompt_len
        self.layer_windows = [0 for _ in range(self.num_layers)]
        for layer_id in range(self.num_layers):
            ratio = self.class3_budget_ratio if layer_id in class3_indices else shared_ratio
            self.layer_windows[layer_id] = floor(ratio * budget_ref)
        self.status = "ready"

    def select_positions(self, layer_id: int, seq_len: int, device: torch.device) -> torch.Tensor:
        if (
            not self.enabled
            or self.status != "ready"
            or self.layer_windows is None
            or not (0 <= layer_id < len(self.layer_windows))
        ):
            return _cached_arange(seq_len, device)
        if self.policy == "sliding_window":
            return select_sliding_window_positions(self.layer_windows[layer_id], seq_len, device)
        return select_sink_recent_positions(
            self.layer_windows[layer_id],
            seq_len,
            self.sink_size,
            device,
        )


def collect_hidden_cosine(batch: Batch, layer_id: int, x_before: torch.Tensor, x_after: torch.Tensor) -> None:
    if not batch.is_prefill:
        return

    offset = 0
    trace: TraceMap = batch.squeeze_trace or {}
    for req in batch.reqs:
        next_offset = offset + req.extend_len
        state = req.squeeze_state
        if state is not None and state.enabled and state.status == "profiling" and req.extend_len > 0:
            cosine = F.cosine_similarity(
                x_before[offset:next_offset].float(),
                x_after[offset:next_offset].float(),
                dim=-1,
            )
            req_trace = trace.setdefault(req.uid, {})
            prev_sum, prev_count = req_trace.get(layer_id, (0.0, 0))
            req_trace[layer_id] = (
                prev_sum + float(cosine.sum().item()),
                prev_count + int(cosine.numel()),
            )
        offset = next_offset

    batch.squeeze_trace = trace


def has_squeeze_profiling_reqs(batch: Batch) -> bool:
    cached = getattr(batch, "_has_squeeze_profiling_reqs", None)
    if cached is not None:
        return cached
    cached = any(
        req.squeeze_state is not None
        and req.squeeze_state.enabled
        and req.squeeze_state.status == "profiling"
        for req in batch.reqs
    )
    setattr(batch, "_has_squeeze_profiling_reqs", cached)
    return cached


def has_layer_visibility_overrides(batch: Batch) -> bool:
    if batch.is_prefill:
        return False
    cached = getattr(batch, "_has_layer_visibility_overrides", None)
    if cached is not None:
        return cached
    cached = any(
        (
            req.squeeze_state is not None
            and req.squeeze_state.enabled
            and req.squeeze_state.status == "ready"
        )
        or (
            req.smartcacher_state is not None
            and req.smartcacher_state.enabled
            and req.smartcacher_state.status == "ready"
        )
        for req in batch.padded_reqs
    )
    setattr(batch, "_has_layer_visibility_overrides", cached)
    return cached


def select_sliding_window_positions(window_tokens: int, seq_len: int, device: torch.device) -> torch.Tensor:
    actual_window = min(max(window_tokens, 1), seq_len)
    start = max(seq_len - actual_window, 0)
    return _cached_arange(seq_len, device)[start:]


def select_sink_recent_positions(
    window_tokens: int,
    seq_len: int,
    sink_size: int,
    device: torch.device,
) -> torch.Tensor:
    if seq_len <= sink_size:
        return _cached_arange(seq_len, device)

    actual_window = min(max(window_tokens, sink_size + 1), seq_len)
    if actual_window >= seq_len:
        return _cached_arange(seq_len, device)

    recent_size = max(actual_window - sink_size, 0)
    sink_positions = _cached_arange(min(sink_size, seq_len), device)
    recent_start = max(seq_len - recent_size, sink_size)
    recent_positions = _cached_arange(seq_len, device)[recent_start:]
    if len(recent_positions) == 0:
        return sink_positions
    return torch.cat([sink_positions, recent_positions]).unique_consecutive()


def build_layer_visible_positions(batch: Batch, layer_id: int, device: torch.device) -> List[torch.Tensor]:
    from minisgl.smartcacher import build_smartcacher_visible_positions

    smartcacher_positions = build_smartcacher_visible_positions(batch, layer_id, device)
    if smartcacher_positions is not None:
        return smartcacher_positions

    result: List[torch.Tensor] = []
    for req in batch.padded_reqs:
        state = req.squeeze_state
        if batch.is_prefill or state is None:
            result.append(_cached_arange(req.device_len, device))
            continue
        result.append(state.select_positions(layer_id, req.device_len, device))
    return result


def _kmeans_1d(values: List[float], k: int, max_iters: int = 32) -> Tuple[List[int], List[float]]:
    tensor = torch.tensor(values, dtype=torch.float64)
    n = len(values)
    if n == 0:
        return [], []

    k = max(1, min(k, n))
    sorted_vals = torch.sort(tensor).values
    if k == 1:
        return [0 for _ in values], [float(sorted_vals.mean().item())]

    initial_indices = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    centers = sorted_vals[initial_indices].clone()
    labels = torch.zeros(n, dtype=torch.long)

    for _ in range(max_iters):
        distances = torch.abs(tensor.unsqueeze(1) - centers.unsqueeze(0))
        new_labels = torch.argmin(distances, dim=1)
        new_centers = centers.clone()
        for idx in range(k):
            mask = new_labels == idx
            if torch.any(mask):
                new_centers[idx] = tensor[mask].mean()
            else:
                farthest_idx = torch.argmax(torch.min(distances, dim=1).values)
                new_centers[idx] = tensor[farthest_idx]
        if torch.equal(new_labels, labels) and torch.allclose(new_centers, centers):
            labels = new_labels
            centers = new_centers
            break
        labels = new_labels
        centers = new_centers

    return labels.tolist(), [float(value.item()) for value in centers]
