from __future__ import annotations

from types import SimpleNamespace

import minisgl.core as core
import minisgl.distributed.info as dist_info
import pytest
import torch
from minisgl.attention.fa import FAMetadata
from minisgl.attention.fi import FIMetadata
from minisgl.core import Batch, Req, SamplingParams
from minisgl.distributed import DistributedInfo, set_tp_info
from minisgl.engine.config import EngineConfig
from minisgl.engine.engine import _adjust_config
from minisgl.scheduler.prefill import ChunkedReq, PrefillAdder, PrefillManager
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.utils import PendingReq
from minisgl.smartcacher import (
    SmartCacherRequestState,
    SmartCacherRuntimeConfig,
    _apply_skewing,
    collect_qk_cosine,
    select_prefetch_positions,
    select_static_positions,
)


class DummyCacheHandle:
    cached_len = 0

    def get_matched_indices(self) -> torch.Tensor:
        return torch.tensor([], dtype=torch.int32)


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    old_tp = dist_info._TP_INFO
    core._GLOBAL_CTX = None
    dist_info._TP_INFO = None
    yield
    core._GLOBAL_CTX = old_ctx
    dist_info._TP_INFO = old_tp


def _make_req(
    uid: int,
    seq_len: int,
    cached_len: int,
    smartcacher_state: SmartCacherRequestState | None = None,
) -> Req:
    return Req(
        input_ids=torch.arange(seq_len, dtype=torch.int32),
        table_idx=uid,
        cached_len=cached_len,
        output_len=4,
        uid=uid,
        sampling_params=SamplingParams(max_tokens=4),
        cache_handle=DummyCacheHandle(),
        smartcacher_state=smartcacher_state,
    )


def _make_ready_state(
    layer_budget_tokens: list[int],
    *,
    prompt_len: int = 16,
    sink_size: int = 2,
    window_size: int = 2,
    alpha_values: list[float] | None = None,
    prefetch_enable: bool = False,
    static_prompt_positions: list[list[int]] | None = None,
) -> SmartCacherRequestState:
    state = SmartCacherRequestState.create(
        SmartCacherRuntimeConfig(
            enable=True,
            sink_size=sink_size,
            window_size=window_size,
            prefetch_enable=prefetch_enable,
            num_layers=len(layer_budget_tokens),
        ),
        prompt_len=prompt_len,
    )
    state.status = "ready"
    state.layer_budget_tokens = layer_budget_tokens
    state.alpha_values = alpha_values or [1.0 for _ in layer_budget_tokens]
    state.normalized_similarity = [0.0 for _ in layer_budget_tokens]
    state.prefetch_enable = prefetch_enable
    state.layer_static_prompt_positions = static_prompt_positions
    return state


def test_budget_planner_and_alpha_planner_follow_expected_formula():
    state = SmartCacherRequestState.create(
        SmartCacherRuntimeConfig(
            enable=True,
            budget_ratio=0.6,
            min_budget_ratio=0.3,
            max_budget_ratio=0.9,
            sink_size=0,
            window_size=1,
            importance_smoothing=0.2,
            base_alpha=0.5,
            alpha_scale=5.0,
            budget_quant_steps=0,
            num_layers=3,
        ),
        prompt_len=1000,
    )
    state.qk_cosine_sums = [0.0, 0.5, 1.0]
    state.qk_cosine_sq_sums = [0.0, 0.25, 1.0]
    state.token_counts = [1, 1, 1]

    state.finalize()

    assert state.status == "ready"
    assert state.layer_budget_tokens is not None
    assert state.layer_profiles is not None
    assert state.alpha_values is not None
    ratios = [value / 1000.0 for value in state.layer_budget_tokens]
    assert sum(ratios) / len(ratios) == pytest.approx(0.6, abs=0.01)
    assert ratios[0] > ratios[1] > ratios[2]
    assert state.normalized_similarity == pytest.approx([0.0, 0.5, 1.0], rel=1e-6)
    expected_retention = [0.9, 0.5, 0.1]
    assert [profile.importance_score for profile in state.layer_profiles] == pytest.approx(
        expected_retention,
        rel=1e-6,
    )
    assert state.layer_profiles[0].importance_score > state.layer_profiles[1].importance_score
    assert state.layer_profiles[1].importance_score > state.layer_profiles[2].importance_score
    assert state.alpha_values[0] > state.alpha_values[1] > state.alpha_values[2]
    summary = state.get_budget_summary()
    assert summary[0]["importance_score"] > summary[1]["importance_score"] > summary[2]["importance_score"]
    assert "qk_std" in summary[0]


def test_collect_qk_cosine_merges_across_chunks():
    state = SmartCacherRequestState.create(
        SmartCacherRuntimeConfig(enable=True, num_layers=2, static_block_size=2),
        prompt_len=6,
    )
    req = _make_req(uid=0, seq_len=2, cached_len=0, smartcacher_state=state)
    batch = Batch(reqs=[req], phase="prefill")
    batch.padded_reqs = batch.reqs
    batch.positions = torch.tensor([0, 1], dtype=torch.int32)

    collect_qk_cosine(
        batch,
        layer_id=0,
        q_before_rope=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        k_before_rope=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )
    state.merge_trace(batch.smartcacher_trace[0], batch.smartcacher_block_trace[0])

    batch.smartcacher_trace = None
    batch.smartcacher_block_trace = None
    batch.positions = torch.tensor([2, 3], dtype=torch.int32)
    collect_qk_cosine(
        batch,
        layer_id=0,
        q_before_rope=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        k_before_rope=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    )
    state.merge_trace(batch.smartcacher_trace[0], batch.smartcacher_block_trace[0])

    assert state.token_counts[0] == 4
    assert state.qk_cosine_sums[0] == pytest.approx(3.0, rel=1e-6)
    assert state.qk_cosine_sq_sums[0] == pytest.approx(3.0, rel=1e-6)
    assert state.block_token_counts[0] == {0: 2, 1: 2}
    assert state.block_cosine_sums[0][0] == pytest.approx(2.0, rel=1e-6)
    assert state.block_cosine_sums[0][1] == pytest.approx(1.0, rel=1e-6)


def test_collect_qk_cosine_noops_without_profiling_requests():
    batch = Batch(reqs=[_make_req(uid=0, seq_len=2, cached_len=0, smartcacher_state=None)], phase="prefill")
    batch.padded_reqs = batch.reqs
    batch.positions = torch.tensor([0, 1], dtype=torch.int32)

    collect_qk_cosine(
        batch,
        layer_id=0,
        q_before_rope=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        k_before_rope=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )

    assert batch.smartcacher_trace is None
    assert batch.smartcacher_block_trace is None


def test_prefill_adder_preserves_smartcacher_state():
    page_table = torch.zeros((4, 16), dtype=torch.int32)
    ctx = core.Context(page_size=1)
    core.set_global_ctx(ctx)
    table_manager = TableManager(4, page_table)
    state = SmartCacherRequestState.create(
        SmartCacherRuntimeConfig(enable=True, num_layers=2),
        prompt_len=5,
    )
    pending = PendingReq(
        uid=7,
        input_ids=torch.arange(5, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=2),
        smartcacher_state=state,
    )
    first_adder = PrefillAdder(
        token_budget=2,
        reserved_size=0,
        cache_manager=SimpleNamespace(match_req=None),
        table_manager=table_manager,
    )
    original_pin_memory = torch.Tensor.pin_memory
    torch.Tensor.pin_memory = lambda self: self
    try:
        chunked = first_adder._add_one_req(pending, DummyCacheHandle(), table_idx=1, cached_len=0)
    finally:
        torch.Tensor.pin_memory = original_pin_memory
    assert isinstance(chunked, ChunkedReq)
    assert chunked.smartcacher_state is state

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
        full_req = second_adder._add_one_req(pending, DummyCacheHandle(), table_idx=1, cached_len=2)
    finally:
        torch.Tensor.pin_memory = original_pin_memory
    assert full_req.smartcacher_state is state
    assert not isinstance(full_req, ChunkedReq)


def test_prefill_manager_skips_disabled_method_states():
    manager = PrefillManager(
        cache_manager=SimpleNamespace(),
        table_manager=SimpleNamespace(),
        decode_manager=SimpleNamespace(),
        squeeze_config=SimpleNamespace(enable=False),
        smartcacher_config=SmartCacherRuntimeConfig(enable=False),
    )
    req = SimpleNamespace(
        uid=1,
        input_ids=torch.arange(4, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=2),
    )

    manager.add_one_req(req)

    pending = manager.pending_list[0]
    assert pending.squeeze_state is None
    assert pending.smartcacher_state is None


def test_static_selector_keeps_sink_and_recent_budget():
    positions = select_static_positions(
        budget_tokens=7,
        seq_len=12,
        sink_size=2,
        window_size=3,
        device=torch.device("cpu"),
    )
    assert positions.tolist() == [0, 1, 7, 8, 9, 10, 11]


def test_finalize_builds_salient_middle_block_plan_for_static_path():
    state = SmartCacherRequestState.create(
        SmartCacherRuntimeConfig(
            enable=True,
            budget_ratio=0.5,
            min_budget_ratio=0.5,
            max_budget_ratio=0.5,
            sink_size=2,
            window_size=2,
            static_block_size=2,
            budget_quant_steps=0,
            num_layers=1,
        ),
        prompt_len=12,
    )
    state.qk_cosine_sums = [0.2]
    state.qk_cosine_sq_sums = [0.04]
    state.token_counts = [1]
    state.block_cosine_sums[0] = {
        0: 1.8,
        1: 1.6,
        2: 0.2,
        3: 1.4,
        4: 1.9,
        5: 1.95,
    }
    state.block_token_counts[0] = {idx: 2 for idx in range(6)}

    state.finalize()

    assert state.layer_budget_tokens == [6]
    assert state.layer_static_prompt_positions == [[0, 1, 4, 5]]


def test_static_selector_uses_salient_middle_blocks_and_recent_tail():
    positions = select_static_positions(
        budget_tokens=6,
        seq_len=12,
        sink_size=2,
        window_size=2,
        device=torch.device("cpu"),
        prompt_len=12,
        static_prompt_positions=[0, 1, 4, 5],
    )
    assert positions.tolist() == [0, 1, 4, 5, 10, 11]


def test_prefetch_selector_uses_threshold_and_topk():
    runtime = SmartCacherRuntimeConfig(
        enable=True,
        prefetch_enable=True,
        partial_weight_dir="dummy",
        num_layers=1,
    )
    runtime.effective_prefetch_enable = True
    runtime._partial_weight_cache[0] = torch.eye(2)
    state = _make_ready_state([6], sink_size=1, window_size=2, alpha_values=[100.0])
    req = _make_req(0, seq_len=10, cached_len=9, smartcacher_state=state)

    positions = select_prefetch_positions(
        req=req,
        layer_id=0,
        state=state,
        runtime=runtime,
        history_slices=[torch.tensor([[1.0, 0.0]])],
        full_page_table=torch.arange(10, dtype=torch.int32).view(1, 10),
        flat_k_cache=torch.tensor(
            [
                [[0.0, 0.0]],
                [[0.1, 0.0]],
                [[0.2, 0.0]],
                [[0.3, 0.0]],
                [[0.4, 0.0]],
                [[0.5, 0.0]],
                [[0.6, 0.0]],
                [[0.7, 0.0]],
                [[0.8, 0.0]],
                [[0.9, 0.0]],
            ],
            dtype=torch.float32,
        ),
        device=torch.device("cpu"),
    )

    assert positions.tolist() == [0, 5, 6, 7, 8, 9]


def test_prefetch_selector_prefers_tokens_supported_by_multiple_heads():
    runtime = SmartCacherRuntimeConfig(
        enable=True,
        prefetch_enable=True,
        partial_weight_dir="dummy",
        num_layers=1,
    )
    runtime.effective_prefetch_enable = True
    runtime._partial_weight_cache[0] = torch.eye(4)
    state = _make_ready_state(
        [3],
        sink_size=1,
        window_size=1,
        alpha_values=[0.1],
        prefetch_enable=True,
    )
    req = _make_req(0, seq_len=6, cached_len=5, smartcacher_state=state)

    positions = select_prefetch_positions(
        req=req,
        layer_id=0,
        state=state,
        runtime=runtime,
        history_slices=[torch.tensor([[1.0, 0.0, 0.0, 1.0]])],
        full_page_table=torch.arange(6, dtype=torch.int32).view(1, 6),
        flat_k_cache=torch.tensor(
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.1, 0.0], [0.0, 0.1]],
                [[0.95, 0.0], [0.0, 0.1]],
                [[0.90, 0.0], [0.0, 0.86]],
                [[0.2, 0.0], [0.0, 0.92]],
                [[0.0, 0.0], [0.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        device=torch.device("cpu"),
    )

    assert positions.tolist() == [0, 3, 5]


def test_prefetch_selector_fills_remaining_quota_from_static_positions():
    runtime = SmartCacherRuntimeConfig(
        enable=True,
        prefetch_enable=True,
        partial_weight_dir="dummy",
        num_layers=1,
    )
    runtime.effective_prefetch_enable = True
    runtime._partial_weight_cache[0] = torch.eye(4)
    state = _make_ready_state(
        [4],
        sink_size=1,
        window_size=1,
        alpha_values=[0.05],
        prefetch_enable=True,
    )
    req = _make_req(0, seq_len=6, cached_len=5, smartcacher_state=state)

    positions = select_prefetch_positions(
        req=req,
        layer_id=0,
        state=state,
        runtime=runtime,
        history_slices=[torch.tensor([[1.0, 0.0, 0.0, 1.0]])],
        full_page_table=torch.arange(6, dtype=torch.int32).view(1, 6),
        flat_k_cache=torch.tensor(
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.1, 0.0], [0.0, 0.1]],
                [[0.2, 0.0], [0.0, 0.2]],
                [[0.90, 0.0], [0.0, 0.90]],
                [[0.3, 0.0], [0.0, 0.2]],
                [[0.0, 0.0], [0.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        device=torch.device("cpu"),
    )

    assert positions.tolist() == [0, 3, 4, 5]


def test_apply_skewing_transforms_query_and_key_with_same_matrix():
    query_states, key_states = _apply_skewing(
        query_states=torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        key_states=torch.tensor([[3.0, 4.0]], dtype=torch.float32),
        skewing_matrix=torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float32),
    )

    assert query_states.tolist() == [[1.0, 4.0]]
    assert key_states.tolist() == [[3.0, 8.0]]


def test_artifact_policy_error_and_disable_modes():
    with pytest.raises(ValueError, match="SmartCacher prefetch artifacts are incomplete"):
        cfg = SmartCacherRuntimeConfig(
            enable=True,
            prefetch_enable=True,
            partial_weight_dir="not-exists",
            num_layers=2,
            prefetch_missing_artifacts="error",
        )
        cfg.finalize_runtime()

    cfg = SmartCacherRuntimeConfig(
        enable=True,
        prefetch_enable=True,
        partial_weight_dir="not-exists",
        num_layers=2,
        prefetch_missing_artifacts="disable",
    )
    cfg.finalize_runtime()
    assert cfg.effective_prefetch_enable is False


def test_compatibility_gates_for_smartcacher():
    set_tp_info(0, 1)

    config = EngineConfig(
        model_path="dummy",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.float16,
        attention_backend="fi",
        page_size=1,
        squeeze_enable=True,
        smartcacher_enable=True,
    )
    with pytest.raises(ValueError, match="cannot be enabled together"):
        _adjust_config(config)

    config = EngineConfig(
        model_path="dummy",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.float16,
        attention_backend="trtllm",
        page_size=1,
        smartcacher_enable=True,
    )
    with pytest.raises(ValueError, match="does not support the TRTLLM"):
        _adjust_config(config)

    config = EngineConfig(
        model_path="dummy",
        tp_info=DistributedInfo(0, 2),
        dtype=torch.float16,
        attention_backend="fi",
        page_size=1,
        smartcacher_enable=True,
        smartcacher_prefetch_enable=True,
    )
    with pytest.raises(ValueError, match="tp_size == 1"):
        _adjust_config(config)


def test_fa_and_fi_metadata_use_smartcacher_static_and_dynamic_views():
    ctx = core.Context(page_size=1)
    ctx.page_table = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [20, 21, 22, 23, 24, 25, 26, 27, 0, 0],
        ],
        dtype=torch.int32,
    )
    core.set_global_ctx(ctx)

    req0 = _make_req(0, seq_len=10, cached_len=9, smartcacher_state=_make_ready_state([6]))
    req1 = _make_req(1, seq_len=8, cached_len=7, smartcacher_state=None)
    batch = Batch(reqs=[req0, req1], phase="decode")
    batch.padded_reqs = batch.reqs

    fa_meta = FAMetadata(
        cu_seqlens_k=torch.tensor([0, 10, 18], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cache_seqlens=torch.tensor([10, 8], dtype=torch.int32),
        max_seqlen_k=10,
        max_seqlen_q=1,
        page_table=ctx.page_table.clone(),
    )
    fa_view = fa_meta.get_layer_view(0, batch)
    assert fa_view.cache_seqlens.tolist() == [6, 8]
    assert fa_view.page_table[0, :6].tolist() == [0, 1, 6, 7, 8, 9]

    batch.smartcacher_layer_positions[0] = [
        torch.tensor([0, 4, 7, 8, 9], dtype=torch.long),
        torch.arange(8, dtype=torch.long),
    ]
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

    assert fi_view.seq_lens_cpu.tolist() == [5, 8]
    assert fi_view.indices.tolist() == [0, 4, 7, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27]


def test_prefetch_layer_view_cache_distinguishes_same_length_different_positions():
    ctx = core.Context(page_size=1)
    ctx.page_table = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.int32)
    core.set_global_ctx(ctx)

    state = _make_ready_state([6, 6], prefetch_enable=True)
    req = _make_req(0, seq_len=10, cached_len=9, smartcacher_state=state)
    batch = Batch(reqs=[req], phase="decode")
    batch.padded_reqs = batch.reqs
    batch.smartcacher_layer_positions[0] = [torch.tensor([0, 4, 7, 8, 9], dtype=torch.long)]
    batch.smartcacher_layer_positions[1] = [torch.tensor([0, 5, 7, 8, 9], dtype=torch.long)]

    fa_meta = FAMetadata(
        cu_seqlens_k=torch.tensor([0, 10], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        cache_seqlens=torch.tensor([10], dtype=torch.int32),
        max_seqlen_k=10,
        max_seqlen_q=1,
        page_table=ctx.page_table.clone(),
    )
    fa_view0 = fa_meta.get_layer_view(0, batch)
    fa_view1 = fa_meta.get_layer_view(1, batch)
    assert fa_view0 is not fa_view1
    assert fa_view0.page_table[0, :5].tolist() == [0, 4, 7, 8, 9]
    assert fa_view1.page_table[0, :5].tolist() == [0, 5, 7, 8, 9]

    original_post_init = FIMetadata.__post_init__
    FIMetadata.__post_init__ = lambda self: None
    try:
        fi_meta = FIMetadata(
            cu_seqlens_q_cpu=torch.tensor([0, 1], dtype=torch.int32),
            cu_seqlens_k_cpu=torch.tensor([0, 10], dtype=torch.int32),
            cu_seqlens_q_gpu=torch.tensor([0, 1], dtype=torch.int32),
            indices=torch.tensor(list(range(10)), dtype=torch.int32),
            last_page_len_cpu=torch.ones(1, dtype=torch.int32),
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim=16,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens_cpu=torch.tensor([10], dtype=torch.int32),
            dtype=torch.float16,
            wrapper=SimpleNamespace(),
        )
        fi_view0 = fi_meta.get_layer_view(0, batch)
        fi_view1 = fi_meta.get_layer_view(1, batch)
    finally:
        FIMetadata.__post_init__ = original_post_init

    assert fi_view0 is not fi_view1
    assert fi_view0.indices.tolist() == [0, 4, 7, 8, 9]
    assert fi_view1.indices.tolist() == [0, 5, 7, 8, 9]


def test_adjust_config_disables_cuda_graph_and_parse_args():
    set_tp_info(0, 1)
    config = EngineConfig(
        model_path="dummy",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.float16,
        attention_backend="fi",
        moe_backend="fused",
        page_size=1,
        smartcacher_enable=True,
        cuda_graph_bs=[1, 2],
        cuda_graph_max_bs=8,
    )
    object.__setattr__(config, "model_config", SimpleNamespace(is_moe=False))
    _adjust_config(config)
    assert config.cuda_graph_bs == []
    assert config.cuda_graph_max_bs == 0

    from minisgl.server.args import parse_args

    args, _ = parse_args(
        [
            "--model-path",
            "dummy-model",
            "--dtype",
            "float16",
            "--smartcacher-enable",
            "--smartcacher-budget-ratio",
            "0.6",
            "--smartcacher-prefetch-enable",
            "--smartcacher-history-layers",
            "2",
            "--smartcacher-static-block-size",
            "16",
            "--smartcacher-fusion-method",
            "simple_average",
            "--smartcacher-prefetch-missing-artifacts",
            "disable",
        ]
    )

    assert args.smartcacher_enable is True
    assert args.smartcacher_budget_ratio == 0.6
    assert args.smartcacher_prefetch_enable is True
    assert args.smartcacher_history_layers == 2
    assert args.smartcacher_static_block_size == 16
    assert args.smartcacher_fusion_method == "simple_average"
    assert args.smartcacher_prefetch_missing_artifacts == "disable"
