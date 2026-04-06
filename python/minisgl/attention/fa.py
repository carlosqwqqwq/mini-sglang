from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.smartcacher import has_dynamic_smartcacher_prefetch
from minisgl.squeeze import build_layer_visible_positions, has_layer_visibility_overrides
from minisgl.utils import is_sm100_supported

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class FACaptureData(BaseCaptureData):
    pass


@dataclass
class FAMetadata(BaseAttnMetadata):
    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int

    page_table: torch.Tensor
    layer_views: dict[int, "FAMetadata"] = field(default_factory=dict, init=False, repr=False)
    _view_by_key: dict[tuple, "FAMetadata"] = field(default_factory=dict, init=False, repr=False)

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q[1 : 1 + bs] - 1

    @staticmethod
    def _positions_fingerprint(pos: torch.Tensor) -> bytes:
        if len(pos) == 0:
            return b""
        return pos.detach().to(dtype=torch.int32, device="cpu").contiguous().numpy().tobytes()

    def _compute_layer_view_key(self, positions: List[torch.Tensor], batch: Batch) -> tuple:
        if not has_dynamic_smartcacher_prefetch(batch):
            return tuple(
                (req.table_idx, len(pos), req.device_len)
                for req, pos in zip(batch.padded_reqs, positions)
            )
        return tuple(
            (
                req.table_idx,
                req.device_len,
                self._positions_fingerprint(pos),
            )
            for req, pos in zip(batch.padded_reqs, positions)
        )

    def get_layer_view(self, layer_id: int, batch: Batch, backend: FlashAttentionBackend | None = None) -> "FAMetadata":
        if batch.is_prefill or self.max_seqlen_q != 1 or not has_layer_visibility_overrides(batch):
            return self
        if layer_id in self.layer_views:
            return self.layer_views[layer_id]

        device = self.page_table.device
        full_page_table = get_global_ctx().page_table
        positions = build_layer_visible_positions(batch, layer_id, device)
        if all(len(pos) == req.device_len for req, pos in zip(batch.padded_reqs, positions)):
            return self

        # Check if positions match a previously computed layer view (multi-key cache)
        view_key = self._compute_layer_view_key(positions, batch)
        cached_view = self._view_by_key.get(view_key)
        if cached_view is not None:
            self.layer_views[layer_id] = cached_view
            return cached_view

        seq_lens = [len(pos) for pos in positions]
        max_len = max(seq_lens, default=0)
        num_reqs = len(positions)

        # Use pre-allocated buffers from backend if available
        page_table = None
        cache_seqlens_buf = None
        cu_seqlens_k_buf = None
        if backend is not None:
            page_table = backend._get_page_table_buf(num_reqs, max_len, device, self.page_table.dtype)
            cache_seqlens_buf = backend._get_seqlens_buf(num_reqs, device)
            cu_seqlens_k_buf = backend._get_cu_seqlens_buf(num_reqs + 1, device)

        if page_table is not None:
            page_table.zero_()
            for idx, (req, pos) in enumerate(zip(batch.padded_reqs, positions)):
                if len(pos) > 0:
                    page_table[idx, : len(pos)] = full_page_table[req.table_idx, pos]
            page_table = page_table[:num_reqs, :max_len]
        else:
            page_table = torch.zeros(
                (num_reqs, max_len),
                dtype=self.page_table.dtype,
                device=device,
            )
            for idx, (req, pos) in enumerate(zip(batch.padded_reqs, positions)):
                if len(pos) > 0:
                    page_table[idx, : len(pos)] = full_page_table[req.table_idx, pos]

        if cache_seqlens_buf is not None:
            for i, sl in enumerate(seq_lens):
                cache_seqlens_buf[i] = sl
            cache_seqlens = cache_seqlens_buf[:num_reqs]
        else:
            cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)

        if cu_seqlens_k_buf is not None:
            cu_seqlens_k_buf[0] = 0
            for i, sl in enumerate(seq_lens):
                cu_seqlens_k_buf[i + 1] = sl
            cu_seqlens_k_buf[: num_reqs + 1].cumsum_(dim=0)
            cu_seqlens_k = cu_seqlens_k_buf[: num_reqs + 1].clone()
        else:
            cu_seqlens_k = torch.tensor([0] + seq_lens, dtype=torch.int32, device=device).cumsum_(dim=0)

        metadata = FAMetadata(
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_q=self.cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_len,
            max_seqlen_q=self.max_seqlen_q,
            page_table=page_table,
        )
        self.layer_views[layer_id] = metadata
        self._view_by_key[view_key] = metadata
        return metadata


class FlashAttentionBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig):
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.page_size = ctx.page_size
        self.capture: FACaptureData | None = None
        self.max_graph_bs = 0
        self.capture_bs: List[int] = []
        self.scale = config.head_dim**-0.5
        self.version = 4 if is_sm100_supported() else 3

        # Pre-allocated reusable buffers for layer views to avoid per-layer GPU allocations
        self._page_table_buf: torch.Tensor | None = None
        self._seqlens_buf: torch.Tensor | None = None
        self._cu_seqlens_buf: torch.Tensor | None = None

    def _get_page_table_buf(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        """Get a pre-allocated page table buffer, growing if needed."""
        needed = (batch_size, max_len)
        if self._page_table_buf is None or self._page_table_buf.shape[0] < needed[0] or self._page_table_buf.shape[1] < needed[1]:
            # Grow with some headroom to avoid frequent reallocation
            alloc_rows = max(needed[0], self._page_table_buf.shape[0] * 2 if self._page_table_buf is not None else needed[0])
            alloc_cols = max(needed[1], self._page_table_buf.shape[1] * 2 if self._page_table_buf is not None else needed[1])
            self._page_table_buf = torch.zeros((alloc_rows, alloc_cols), dtype=dtype, device=device)
        return self._page_table_buf

    def _get_seqlens_buf(self, batch_size: int, device: torch.device) -> torch.Tensor | None:
        """Get a pre-allocated cache_seqlens buffer, growing if needed."""
        if self._seqlens_buf is None or self._seqlens_buf.shape[0] < batch_size:
            alloc_size = max(batch_size, self._seqlens_buf.shape[0] * 2 if self._seqlens_buf is not None else batch_size)
            self._seqlens_buf = torch.zeros(alloc_size, dtype=torch.int32, device=device)
        return self._seqlens_buf

    def _get_cu_seqlens_buf(self, size: int, device: torch.device) -> torch.Tensor | None:
        """Get a pre-allocated cu_seqlens buffer, growing if needed."""
        if self._cu_seqlens_buf is None or self._cu_seqlens_buf.shape[0] < size:
            alloc_size = max(size, self._cu_seqlens_buf.shape[0] * 2 if self._cu_seqlens_buf is not None else size)
            self._cu_seqlens_buf = torch.zeros(alloc_size, dtype=torch.int32, device=device)
        return self._cu_seqlens_buf

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        metadata = batch.attn_metadata.get_layer_view(layer_id, batch, backend=self)
        assert isinstance(metadata, FAMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        return _fa_sgl_impl(
            q=q,
            k_cache=self.kvcache.k_cache(layer_id),
            v_cache=self.kvcache.v_cache(layer_id),
            page_table=metadata.page_table,
            cache_seqlens=metadata.cache_seqlens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seqlen_q,
            softmax_scale=self.scale,
            version=self.version,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs

        padded_size = len(reqs)
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_k = max(seqlens_k)
        max_seqlen_q = max(seqlens_q)
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.kvcache.device
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)
        cache_seqlens = cache_seqlens.to(device, non_blocking=True)
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)

        if max_seqlen_q == 1:
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
            cu_seqlens_q = cu_seqlens_k
        else:  # normal extend prefill, with partial cache hit
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(self.kvcache.device, non_blocking=True)

        page_table = get_global_ctx().page_table
        new_page_table = torch.stack(  # NOTE: global page table treat page_size = 1, we need slice
            [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]
        )
        if self.page_size > 1:
            new_page_table.div_(self.page_size, rounding_mode="floor")
        batch.attn_metadata = FAMetadata(
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_q=cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            page_table=new_page_table,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        capture = FACaptureData.create(max_bs, max_seq_len // self.page_size, self.kvcache.device)
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        assert (bs := batch.size) in self.capture_bs and self.capture
        capture = self.capture
        metadata = FAMetadata(
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],
            cache_seqlens=capture.seq_lens[:bs],
            max_seqlen_k=capture.page_table.size(1) * self.page_size,
            max_seqlen_q=1,  # decode only
            page_table=capture.page_table[:bs, :],
        )
        batch.attn_metadata = metadata

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FAMetadata)
        assert self.capture is not None and bs in self.capture_bs
        # cu_seqlens_q is always [0, 1, 2, ..., bs] for decode (i.e. no-op)
        table_len = metadata.page_table.size(1)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)


def _fa_sgl_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    version: int,
    sm_margin: int = 0,
    window_size: Tuple[int, int] = (-1, -1),  # -1 means infinite context window
    softcap: float = 0.0,  # 0.0 means deactivated
    num_splits: int = 0,  # Can be tuned for speed
    pack_gqa: bool | None = None,  # Can be tuned for speed
    causal: bool = True,
) -> torch.Tensor:
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
    except ImportError as e:
        raise ImportError(
            "sgl_kernel.flash_attn is not found. Please install it with `pip install sgl-kernel`.\n"
            "If you're sure it's correctly installed, try `apt update && apt install libnuma1`."
        ) from e

    return flash_attn_with_kvcache(  # type: ignore
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k_new=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
        sm_margin=sm_margin,
        window_size=window_size,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        causal=causal,
        ver=version,  # TODO: support FA4 on blackwell
    )
