from __future__ import annotations

import time
from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias

import torch
from minisgl.core import Batch, Req
from minisgl.env import ENV
from minisgl.metrics import SchedulerMetrics
from minisgl.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    DetokenizeMsg,
    ExitMsg,
    UserMsg,
)
from minisgl.scheduler.prefill import ChunkedReq
from minisgl.smartcacher import SmartCacherRuntimeConfig
from minisgl.squeeze import SqueezeRuntimeConfig
from minisgl.utils import init_logger, load_tokenizer

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .prefill import PrefillManager
from .table import TableManager

if TYPE_CHECKING:
    from minisgl.engine import BatchSamplingArgs, ForwardOutput


logger = init_logger(__name__)

Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: Indice2D  # (req_mapping, seq_lens or 0)


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from minisgl.engine import Engine

        self.engine = Engine(config)

        # use another stream to overlap metadata processing with computation
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)

        # initialize other managers
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)
        self.cache_manager = CacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type
        )
        self.squeeze_config = SqueezeRuntimeConfig(
            enable=config.squeeze_enable,
            policy=config.squeeze_policy,
            importance_method=config.squeeze_importance_method,
            cluster_count=config.squeeze_cluster_count,
            init_budget_ratio=config.squeeze_init_budget_ratio,
            class3_budget_ratio=config.squeeze_class3_budget_ratio,
            sink_size=config.squeeze_sink_size,
            budget_ref_tokens=config.squeeze_budget_ref_tokens,
            num_layers=config.model_config.num_layers,
            model_type=config.model_config.model_type,
        )
        self.smartcacher_config = SmartCacherRuntimeConfig(
            enable=config.smartcacher_enable,
            budget_ratio=config.smartcacher_budget_ratio,
            min_budget_ratio=config.smartcacher_min_budget_ratio,
            max_budget_ratio=config.smartcacher_max_budget_ratio,
            budget_quant_steps=config.smartcacher_budget_quant_steps,
            window_size=config.smartcacher_window_size,
            sink_size=config.smartcacher_sink_size,
            static_block_size=config.smartcacher_static_block_size,
            importance_method=config.smartcacher_importance_method,
            importance_smoothing=config.smartcacher_importance_smoothing,
            prefetch_enable=config.smartcacher_prefetch_enable,
            history_layers=config.smartcacher_history_layers,
            fusion_method=config.smartcacher_fusion_method,
            base_alpha=config.smartcacher_base_alpha,
            alpha_scale=config.smartcacher_alpha_scale,
            partial_weight_dir=config.smartcacher_partial_weight_dir,
            skewing_matrix_path=config.smartcacher_skewing_matrix_path,
            partial_weight_ratio=config.smartcacher_partial_weight_ratio,
            prefetch_missing_artifacts=config.smartcacher_prefetch_missing_artifacts,
            num_layers=config.model_config.num_layers,
            model_type=config.model_config.model_type,
        )
        self.smartcacher_config.finalize_runtime()
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager,
            self.table_manager,
            self.decode_manager,
            self.squeeze_config,
            self.smartcacher_config,
        )

        # some alias for easy access
        self.finished_reqs: Set[Req] = set()
        self.tokenizer = load_tokenizer(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = config.max_extend_tokens
        # self.config = config

        # Metrics collector for observability
        self._metrics = SchedulerMetrics()
        self._metrics_flush_counter: int = 0

        # Initialize the I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()
        self._maybe_flush_metrics(force=True)

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.

        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.
        """
        blocking = not (
            last_data is not None  # don't block if we have a batch to be processed
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(last_data)
        return ongoing_data

    def normal_loop(self) -> None:
        blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(ongoing_data)

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        if ENV.DISABLE_OVERLAP_SCHEDULING:
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                while True:
                    self.normal_loop()
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)

    def shutdown(self) -> None:
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()

    def _process_last_data(self, last_data: ForwardData | None) -> None:
        if last_data is None:
            return

        batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]
        copy_done.synchronize()
        reply: List[DetokenizeMsg] = []
        new_finished_reqs: Set[Req] = set()
        with self.cache_manager.lazy_free_region():
            for i, req in enumerate(batch.reqs):
                if isinstance(req, ChunkedReq):
                    continue
                next_token = next_tokens_cpu[i]
                req.append_host(next_token.unsqueeze(0))
                next_token = int(next_token.item())
                finished = not req.can_decode
                if not req.sampling_params.ignore_eos:
                    finished |= next_token == self.eos_token_id
                reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

                # NOTE: overlap scheduling may make the request freed twice, skip second free
                if finished and req not in self.finished_reqs:
                    self.decode_manager.remove_req(req)
                    self._free_req_resources(req)
                    new_finished_reqs.add(req)
                    # Record request completion in metrics
                    self._metrics.on_request_finish(req.uid)
                elif batch.is_prefill:  # for prefill, non-chunk req, cache the prefix
                    self.cache_manager.cache_req(req, finished=False)

        self.finished_reqs = new_finished_reqs
        self.send_result(reply)
        self._maybe_flush_metrics()

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("Received user msg: %s", msg)
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            max_output_len = max_seq_len - input_len
            if max_output_len <= 0:
                return logger.warning_rank0(
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
            if msg.sampling_params.max_tokens > max_output_len:
                msg.sampling_params.max_tokens = max_output_len
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )
            self.prefill_manager.add_one_req(msg)
        elif isinstance(msg, AbortBackendMsg):
            logger.debug_rank0("Aborting request %d", msg.uid)
            req_to_free = self.prefill_manager.abort_req(msg.uid)
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
            if req_to_free is not None:
                self._free_req_resources(req_to_free)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _free_req_resources(self, req: Req) -> None:
        self.table_manager.free(req.table_idx)
        self.cache_manager.cache_req(req, finished=True)

    def _maybe_flush_metrics(self, force: bool = False) -> None:
        """Flush scheduler metrics to the shared file every ~10 iterations."""
        self._metrics_flush_counter += 1
        if force or self._metrics_flush_counter % 10 == 0:
            self._metrics.flush_to_file()

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        batch.positions = _make_positions(batch, self.device)
        input_mapping = _make_input_tuple(batch, self.device)
        write_mapping = _make_write_tuple(batch, self.device)
        batch.out_loc = self.engine.page_table[input_mapping]
        batch.smartcacher_runtime = self.smartcacher_config
        batch.smartcacher_hidden_history = []
        batch.smartcacher_layer_positions = {}
        self.engine.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def _schedule_next_batch(self) -> ForwardInput | None:
        # TODO: support other policies: e.g. DECODE first
        batch = (
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )
        if batch is None:
            return None

        # Instrument per-request timing for the scheduled phase
        if batch.is_prefill:
            for req in batch.reqs:
                if not isinstance(req, ChunkedReq):
                    self._metrics.on_prefill_start(req.uid)
        else:
            for req in batch.reqs:
                self._metrics.on_decode_start(req.uid)

        return self._prepare_batch(batch)

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        batch.input_ids = self.token_pool[input_mapping]
        forward_output = self.engine.forward_batch(batch, sample_args)
        self._finalize_prefill_batch(batch)
        self.token_pool[output_mapping] = forward_output.next_tokens_gpu
        self.decode_manager.filter_reqs(forward_input.batch.reqs)

        # Instrument: record prefill end or decode token
        if batch.is_prefill:
            for req in batch.reqs:
                if not isinstance(req, ChunkedReq):
                    self._metrics.on_prefill_end(req.uid)
                    # Log budget summary after SmartCacher finalizes
                    if req.smartcacher_state is not None:
                        summary = req.smartcacher_state.get_budget_summary()
                        if summary:
                            self._metrics.add_budget_summary(summary)
                            self._metrics.set_kv_cache_per_layer(summary)
        else:
            for req in batch.reqs:
                self._metrics.on_decode_token(req.uid)

        return forward_output

    def _finalize_prefill_batch(self, batch: Batch) -> None:
        if not batch.is_prefill:
            return
        trace = batch.squeeze_trace or {}
        smartcacher_trace = batch.smartcacher_trace or {}
        smartcacher_block_trace = batch.smartcacher_block_trace or {}
        for req in batch.reqs:
            state = req.squeeze_state
            if state is None:
                pass
            else:
                state.merge_trace(trace.get(req.uid))
                if not isinstance(req, ChunkedReq):
                    state.finalize()
            smart_state = req.smartcacher_state
            if smart_state is None:
                continue
            smart_state.merge_trace(
                smartcacher_trace.get(req.uid),
                smartcacher_block_trace.get(req.uid),
            )
            if not isinstance(req, ChunkedReq):
                smart_state.finalize()


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    return indices_host.to(device, non_blocking=True)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)
