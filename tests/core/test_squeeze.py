from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import minisgl.core as core
from minisgl.attention.fa import FAMetadata
from minisgl.attention.fi import FIMetadata
from minisgl.attention.trtllm import TRTLLMMetadata
from minisgl.core import Batch, Req, SamplingParams
from minisgl.distributed import set_tp_info
from minisgl.distributed import DistributedInfo
from minisgl.engine.config import EngineConfig
from minisgl.engine.engine import _adjust_config
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillAdder
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.utils import PendingReq
from minisgl.squeeze import (
    SqueezeRequestState,
    SqueezeRuntimeConfig,
    collect_hidden_cosine,
    select_sink_recent_positions,
)


class DummyCacheHandle:
    cached_len = 0

    def get_matched_indices(self) -> torch.Tensor:
        return torch.tensor([], dtype=torch.int32)


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_req(
    uid: int,
    seq_len: int,
    cached_len: int,
    squeeze_state: SqueezeRequestState | None = None,
) -> Req:
    return Req(
        input_ids=torch.arange(seq_len, dtype=torch.int32),
        table_idx=uid,
        cached_len=cached_len,
        output_len=4,
        uid=uid,
        sampling_params=SamplingParams(max_tokens=4),
        cache_handle=DummyCacheHandle(),
        squeeze_state=squeeze_state,
    )


def _make_ready_state(
    policy: str,
    layer_windows: list[int],
    *,
    sink_size: int = 4,
) -> SqueezeRequestState:
    state = SqueezeRequestState.create(
        SqueezeRuntimeConfig(
            enable=True,
            policy=policy,  # type: ignore[arg-type]
            sink_size=sink_size,
            num_layers=len(layer_windows),
        ),
        prompt_len=16,
    )
    state.status = "ready"
    state.layer_windows = layer_windows
    return state


def test_layer_budget_planner_assigns_highest_cluster_to_class3():
    state = SqueezeRequestState.create(
        SqueezeRuntimeConfig(
            enable=True,
            policy="sliding_window",
            cluster_count=3,
            init_budget_ratio=0.5,
            class3_budget_ratio=0.25,
            num_layers=6,
        ),
        prompt_len=100,
    )
    state.cosine_sums = [0.10, 0.11, 0.50, 0.51, 0.90, 0.91]
    state.token_counts = [1, 1, 1, 1, 1, 1]

    state.finalize()

    assert state.status == "ready"
    assert state.layer_windows == [62, 62, 62, 62, 25, 25]


def test_sink_recent_selector_keeps_sink_and_recent_tokens():
    positions = select_sink_recent_positions(6, seq_len=10, sink_size=4, device=torch.device("cpu"))
    assert positions.tolist() == [0, 1, 2, 3, 8, 9]


def test_collect_hidden_cosine_merges_across_prefill_chunks():
    state = SqueezeRequestState.create(
        SqueezeRuntimeConfig(enable=True, policy="sliding_window", num_layers=2),
        prompt_len=6,
    )
    req = _make_req(uid=0, seq_len=2, cached_len=0, squeeze_state=state)
    batch = Batch(reqs=[req], phase="prefill")
    batch.padded_reqs = batch.reqs

    collect_hidden_cosine(
        batch,
        layer_id=0,
        x_before=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        x_after=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )
    state.merge_trace(batch.squeeze_trace[0])

    batch.squeeze_trace = None
    collect_hidden_cosine(
        batch,
        layer_id=0,
        x_before=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        x_after=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    )
    state.merge_trace(batch.squeeze_trace[0])

    assert state.token_counts[0] == 4
    assert pytest.approx(state.cosine_sums[0], rel=1e-6) == 3.0


def test_prefill_adder_preserves_squeeze_state_from_pending_to_chunked_and_final_req():
    page_table = torch.zeros((4, 16), dtype=torch.int32)
    ctx = core.Context(page_size=1)
    core.set_global_ctx(ctx)
    table_manager = TableManager(4, page_table)
    first_adder = PrefillAdder(
        token_budget=2,
        reserved_size=0,
        cache_manager=SimpleNamespace(match_req=None),
        table_manager=table_manager,
    )
    state = SqueezeRequestState.create(
        SqueezeRuntimeConfig(enable=True, policy="sliding_window", num_layers=2),
        prompt_len=5,
    )
    pending = PendingReq(
        uid=7,
        input_ids=torch.arange(5, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=2),
        squeeze_state=state,
    )
    original_pin_memory = torch.Tensor.pin_memory
    torch.Tensor.pin_memory = lambda self: self
    try:
        chunked = first_adder._add_one_req(pending, DummyCacheHandle(), table_idx=1, cached_len=0)
    finally:
        torch.Tensor.pin_memory = original_pin_memory
    assert isinstance(chunked, ChunkedReq)
    assert chunked.squeeze_state is state

    pending.chunked_req = chunked
    pending.chunked_req.cached_len = 2
    second_adder = PrefillAdder(
        token_budget=3,
        reserved_size=0,
        cache_manager=SimpleNamespace(match_req=None),
        table_manager=table_manager,
    )
    original_pin_memory = torch.Tensor.pin_memory
    torch.Tensor.pin_memory = lambda self: self
    try:
        second = second_adder._add_one_req(pending, DummyCacheHandle(), table_idx=1, cached_len=2)
    finally:
        torch.Tensor.pin_memory = original_pin_memory
    assert second.squeeze_state is state
    assert not isinstance(second, ChunkedReq)


def test_fa_and_trtllm_metadata_layer_views_follow_request_specific_windows():
    ctx = core.Context(page_size=1)
    ctx.page_table = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [20, 21, 22, 23, 24, 25, 26, 27, 0, 0],
        ],
        dtype=torch.int32,
    )
    core.set_global_ctx(ctx)

    ready_state = _make_ready_state("sink_recent", [6, 6], sink_size=4)
    req0 = _make_req(0, seq_len=10, cached_len=9, squeeze_state=ready_state)
    req1 = _make_req(1, seq_len=8, cached_len=7, squeeze_state=None)
    batch = Batch(reqs=[req0, req1], phase="decode")
    batch.padded_reqs = batch.reqs

    fa_meta = FAMetadata(
        cu_seqlens_k=torch.tensor([0, 10, 18], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cache_seqlens=torch.tensor([10, 8], dtype=torch.int32),
        max_seqlen_k=10,
        max_seqlen_q=1,
        page_table=torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                [20, 21, 22, 23, 24, 25, 26, 27, 0, 0],
            ],
            dtype=torch.int32,
        ),
    )
    fa_view = fa_meta.get_layer_view(0, batch)
    assert fa_view.cache_seqlens.tolist() == [6, 8]
    assert fa_view.page_table[0, :6].tolist() == [0, 1, 2, 3, 8, 9]

    trt_meta = TRTLLMMetadata(
        cu_seqlens_k=torch.tensor([0, 10, 18], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cache_seqlens=torch.tensor([10, 8], dtype=torch.int32),
        max_seqlen_k=10,
        max_seqlen_q=1,
        page_table=fa_meta.page_table.clone(),
    )
    trt_view = trt_meta.get_layer_view(0, batch)
    assert trt_view.cache_seqlens.tolist() == [6, 8]
    assert trt_view.page_table[0, :6].tolist() == [0, 1, 2, 3, 8, 9]


def test_fi_metadata_layer_view_uses_ragged_indices():
    ctx = core.Context(page_size=1)
    ctx.page_table = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [20, 21, 22, 23, 24, 25, 26, 27, 0, 0],
        ],
        dtype=torch.int32,
    )
    core.set_global_ctx(ctx)

    req0 = _make_req(0, seq_len=10, cached_len=9, squeeze_state=_make_ready_state("sink_recent", [6]))
    req1 = _make_req(1, seq_len=8, cached_len=7, squeeze_state=None)
    batch = Batch(reqs=[req0, req1], phase="decode")
    batch.padded_reqs = batch.reqs

    original_post_init = FIMetadata.__post_init__
    FIMetadata.__post_init__ = lambda self: None
    try:
        fi_meta = FIMetadata(
            cu_seqlens_q_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
            cu_seqlens_k_cpu=torch.tensor([0, 10, 18], dtype=torch.int32),
            cu_seqlens_q_gpu=torch.tensor([0, 1, 2], dtype=torch.int32),
            indices=torch.tensor(list(range(10)) + list(range(20, 28)), dtype=torch.int32),
            last_page_len_cpu=torch.ones(2, dtype=torch.int32),
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=16,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens_cpu=torch.tensor([10, 8], dtype=torch.int32),
            dtype=torch.float16,
            wrapper=SimpleNamespace(),
        )
        fi_view = fi_meta.get_layer_view(0, batch)
    finally:
        FIMetadata.__post_init__ = original_post_init

    assert fi_view.seq_lens_cpu.tolist() == [6, 8]
    assert fi_view.indices.tolist() == [0, 1, 2, 3, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27]


def test_metadata_disabled_path_returns_original_metadata():
    ctx = core.Context(page_size=1)
    ctx.page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    core.set_global_ctx(ctx)
    meta = FAMetadata(
        cu_seqlens_k=torch.tensor([0, 4], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        cache_seqlens=torch.tensor([4], dtype=torch.int32),
        max_seqlen_k=4,
        max_seqlen_q=1,
        page_table=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
    )
    req = _make_req(0, seq_len=4, cached_len=3, squeeze_state=None)
    batch = Batch(reqs=[req], phase="decode")
    batch.padded_reqs = batch.reqs
    assert meta.get_layer_view(0, batch) is meta


def test_page_size_must_be_one_when_squeeze_is_enabled():
    config = EngineConfig(
        model_path="dummy",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.float16,
        attention_backend="fi",
        page_size=2,
        squeeze_enable=True,
    )
    with pytest.raises(ValueError, match="page_size == 1"):
        _adjust_config(config)


def test_adjust_config_disables_cuda_graph_when_squeeze_enabled():
    set_tp_info(0, 1)
    config = EngineConfig(
        model_path="dummy",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.float16,
        attention_backend="fi",
        moe_backend="fused",
        page_size=1,
        squeeze_enable=True,
        cuda_graph_bs=[1, 2],
        cuda_graph_max_bs=8,
    )
    object.__setattr__(config, "model_config", SimpleNamespace(is_moe=False))
    _adjust_config(config)
    assert config.cuda_graph_bs == []
    assert config.cuda_graph_max_bs == 0


def test_server_args_parse_new_squeeze_options():
    from minisgl.server.args import parse_args

    args, _ = parse_args(
        [
            "--model-path",
            "dummy-model",
            "--dtype",
            "float16",
            "--squeeze-enable",
            "--squeeze-policy",
            "sink_recent",
            "--squeeze-init-budget-ratio",
            "0.5",
            "--squeeze-class3-budget-ratio",
            "0.25",
            "--squeeze-budget-ref-tokens",
            "8000",
        ]
    )

    assert args.squeeze_enable is True
    assert args.squeeze_policy == "sink_recent"
    assert args.squeeze_init_budget_ratio == 0.5
    assert args.squeeze_class3_budget_ratio == 0.25
    assert args.squeeze_budget_ref_tokens == 8000
