from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List, Tuple

import torch
from minisgl.distributed import DistributedInfo
from minisgl.scheduler import SchedulerConfig
from minisgl.utils import init_logger


@dataclass(frozen=True)
class ServerArgs(SchedulerConfig):
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    num_tokenizer: int = 0
    silent_output: bool = False

    @property
    def share_tokenizer(self) -> bool:
        return self.num_tokenizer == 0

    @property
    def zmq_frontend_addr(self) -> str:
        return "ipc:///tmp/minisgl_3" + self._unique_suffix

    @property
    def zmq_tokenizer_addr(self) -> str:
        if self.share_tokenizer:
            return self.zmq_detokenizer_addr
        result = "ipc:///tmp/minisgl_4" + self._unique_suffix
        assert result != self.zmq_detokenizer_addr
        return result

    @property
    def tokenizer_create_addr(self) -> bool:
        return self.share_tokenizer

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def frontend_create_tokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def distributed_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.server_port + 1}"


def parse_args(args: List[str], run_shell: bool = False) -> Tuple[ServerArgs, bool]:
    """
    Parse command line arguments and return an EngineConfig.

    Args:
        args: Command line arguments (e.g., sys.argv[1:])

    Returns:
        EngineConfig instance with parsed arguments
    """
    from minisgl.attention import validate_attn_backend
    from minisgl.kvcache import SUPPORTED_CACHE_MANAGER
    from minisgl.moe import SUPPORTED_MOE_BACKENDS

    parser = argparse.ArgumentParser(description="MiniSGL Server Arguments")

    parser.add_argument(
        "--model-path",
        "--model",
        type=str,
        required=True,
        help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Data type for model weights and activations. 'auto' will use FP16 for FP32/FP16 models and BF16 for BF16 models.",
    )

    parser.add_argument(
        "--tensor-parallel-size",
        "--tp-size",
        type=int,
        default=1,
        help="The tensor parallelism size.",
    )

    parser.add_argument(
        "--max-running-requests",
        type=int,
        dest="max_running_req",
        default=ServerArgs.max_running_req,
        help="The maximum number of running requests.",
    )

    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=ServerArgs.max_seq_len_override,
        help="The maximum sequence length override.",
    )

    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=ServerArgs.memory_ratio,
        help="The fraction of GPU memory to use for KV cache.",
    )

    assert ServerArgs.use_dummy_weight == False
    parser.add_argument(
        "--dummy-weight",
        action="store_true",
        dest="use_dummy_weight",
        help="Use dummy weights for testing.",
    )

    assert ServerArgs.use_pynccl == True
    parser.add_argument(
        "--disable-pynccl",
        action="store_false",
        dest="use_pynccl",
        help="Disable PyNCCL for tensor parallelism.",
    )

    parser.add_argument(
        "--host",
        type=str,
        dest="server_host",
        default=ServerArgs.server_host,
        help="The host address for the server.",
    )

    parser.add_argument(
        "--port",
        type=int,
        dest="server_port",
        default=ServerArgs.server_port,
        help="The port number for the server to listen on.",
    )

    parser.add_argument(
        "--cuda-graph-max-bs",
        "--graph",
        type=int,
        default=ServerArgs.cuda_graph_max_bs,
        help="The maximum batch size for CUDA graph capture. None means auto-tuning based on the GPU memory.",
    )

    parser.add_argument(
        "--num-tokenizer",
        "--tokenizer-count",
        type=int,
        default=ServerArgs.num_tokenizer,
        help="The number of tokenizer processes to launch. 0 means the tokenizer is shared with the detokenizer.",
    )

    parser.add_argument(
        "--max-prefill-length",
        "--max-extend-length",
        type=int,
        dest="max_extend_tokens",
        default=ServerArgs.max_extend_tokens,
        help="Chunk Prefill maximum chunk size in tokens.",
    )

    parser.add_argument(
        "--num-pages",
        dest="num_page_override",
        type=int,
        default=ServerArgs.num_page_override,
        help="Set the maximum number of pages for KVCache.",
    )

    parser.add_argument(
        "--page-size",
        type=int,
        default=ServerArgs.page_size,
        help="Set the page size for system management.",
    )

    parser.add_argument(
        "--attention-backend",
        "--attn",
        type=validate_attn_backend,
        default=ServerArgs.attention_backend,
        help="The attention backend to use. If two backends are specified,"
        " the first one is used for prefill and the second one for decode.",
    )

    parser.add_argument(
        "--model-source",
        type=str,
        default="huggingface",
        choices=["huggingface", "modelscope"],
        help="The source to download model from. Either 'huggingface' or 'modelscope'.",
    )

    parser.add_argument(
        "--cache-type",
        type=str,
        default=ServerArgs.cache_type,
        choices=SUPPORTED_CACHE_MANAGER.supported_names(),
        help="The KV cache management strategy.",
    )

    parser.add_argument(
        "--squeeze-enable",
        action="store_true",
        dest="squeeze_enable",
        help="Enable SqueezeAttention-style per-request layer budgets.",
    )

    parser.add_argument(
        "--squeeze-policy",
        type=str,
        default=ServerArgs.squeeze_policy,
        choices=["auto", "sliding_window", "sink_recent"],
        help="Per-layer visibility policy used during decode.",
    )

    parser.add_argument(
        "--squeeze-importance-method",
        type=str,
        default=ServerArgs.squeeze_importance_method,
        choices=["hidden_cosine"],
        help="Importance metric used during prompt profiling.",
    )

    parser.add_argument(
        "--squeeze-cluster-count",
        type=int,
        default=ServerArgs.squeeze_cluster_count,
        help="Number of clusters for per-layer budget planning.",
    )

    parser.add_argument(
        "--squeeze-init-budget-ratio",
        type=float,
        default=ServerArgs.squeeze_init_budget_ratio,
        help="Initial per-layer budget ratio before clustering.",
    )

    parser.add_argument(
        "--squeeze-class3-budget-ratio",
        type=float,
        default=ServerArgs.squeeze_class3_budget_ratio,
        help="Budget ratio assigned to the highest-importance cluster.",
    )

    parser.add_argument(
        "--squeeze-sink-size",
        type=int,
        default=ServerArgs.squeeze_sink_size,
        help="Sink token count for the sink+recent policy.",
    )

    parser.add_argument(
        "--squeeze-budget-ref-tokens",
        type=int,
        default=ServerArgs.squeeze_budget_ref_tokens,
        help="Optional fixed prompt length used for budget planning.",
    )

    parser.add_argument(
        "--smartcacher-enable",
        action="store_true",
        dest="smartcacher_enable",
        help="Enable SmartCacher-style per-request continuous layer budgets.",
    )

    parser.add_argument(
        "--smartcacher-budget-ratio",
        type=float,
        default=ServerArgs.smartcacher_budget_ratio,
        help="Target mean retention ratio across all layers.",
    )

    parser.add_argument(
        "--smartcacher-min-budget-ratio",
        type=float,
        default=ServerArgs.smartcacher_min_budget_ratio,
        help="Lower bound for per-layer retention ratio.",
    )

    parser.add_argument(
        "--smartcacher-max-budget-ratio",
        type=float,
        default=ServerArgs.smartcacher_max_budget_ratio,
        help="Upper bound for per-layer retention ratio.",
    )

    parser.add_argument(
        "--smartcacher-window-size",
        type=int,
        default=ServerArgs.smartcacher_window_size,
        help="Recent-window size always kept by SmartCacher.",
    )

    parser.add_argument(
        "--smartcacher-sink-size",
        type=int,
        default=ServerArgs.smartcacher_sink_size,
        help="Sink token count always kept by SmartCacher.",
    )

    parser.add_argument(
        "--smartcacher-static-block-size",
        type=int,
        default=ServerArgs.smartcacher_static_block_size,
        help="Logical block size used by SmartCacher static middle-block selection.",
    )

    parser.add_argument(
        "--smartcacher-importance-method",
        type=str,
        default=ServerArgs.smartcacher_importance_method,
        choices=["qk_cosine"],
        help="Importance metric used during SmartCacher prompt profiling.",
    )

    parser.add_argument(
        "--smartcacher-importance-smoothing",
        type=float,
        default=ServerArgs.smartcacher_importance_smoothing,
        help="Smoothing factor for SmartCacher retention preferences.",
    )

    parser.add_argument(
        "--smartcacher-prefetch-enable",
        action="store_true",
        dest="smartcacher_prefetch_enable",
        help="Enable dynamic SmartCacher prefetch based on layer history.",
    )

    parser.add_argument(
        "--smartcacher-history-layers",
        type=int,
        default=ServerArgs.smartcacher_history_layers,
        help="Number of previous layers used by SmartCacher query prediction.",
    )

    parser.add_argument(
        "--smartcacher-fusion-method",
        type=str,
        default=ServerArgs.smartcacher_fusion_method,
        choices=["weighted_sum", "attention_fusion", "concatenation", "simple_average"],
        help="History fusion method used by SmartCacher prefetch.",
    )

    parser.add_argument(
        "--smartcacher-base-alpha",
        type=float,
        default=ServerArgs.smartcacher_base_alpha,
        help="Base alpha value used by SmartCacher prefetch thresholding.",
    )

    parser.add_argument(
        "--smartcacher-alpha-scale",
        type=float,
        default=ServerArgs.smartcacher_alpha_scale,
        help="Scale applied to normalized similarity when deriving alpha.",
    )

    parser.add_argument(
        "--smartcacher-partial-weight-dir",
        type=str,
        default=ServerArgs.smartcacher_partial_weight_dir,
        help="Directory containing per-layer partial_weight_q artifacts.",
    )

    parser.add_argument(
        "--smartcacher-skewing-matrix-path",
        type=str,
        default=ServerArgs.smartcacher_skewing_matrix_path,
        help="Optional skewing matrix artifact used by SmartCacher prefetch.",
    )

    parser.add_argument(
        "--smartcacher-partial-weight-ratio",
        type=float,
        default=ServerArgs.smartcacher_partial_weight_ratio,
        help="Recorded partial weight ratio for experiment bookkeeping.",
    )

    parser.add_argument(
        "--smartcacher-prefetch-missing-artifacts",
        type=str,
        default=ServerArgs.smartcacher_prefetch_missing_artifacts,
        choices=["error", "disable"],
        help="Whether missing SmartCacher prefetch artifacts should error or degrade to static mode.",
    )

    parser.add_argument(
        "--smartcacher-budget-quant-steps",
        type=int,
        default=ServerArgs.smartcacher_budget_quant_steps,
        help="Quantize per-layer budgets into N discrete steps to reduce unique FlashInfer plan() calls. 0=disabled.",
    )

    parser.add_argument(
        "--moe-backend",
        default=ServerArgs.moe_backend,
        choices=["auto"] + SUPPORTED_MOE_BACKENDS.supported_names(),
        help="The MoE backend to use.",
    )

    parser.add_argument(
        "--benchmark-mode",
        action="store_true",
        dest="benchmark_mode",
        help="Disable CUDA Graph for ALL configs (including baseline) to ensure "
        "fair performance comparisons between baseline and SmartCacher.",
    )

    parser.add_argument(
        "--shell-mode",
        action="store_true",
        help="Run the server in shell mode.",
    )

    # Parse arguments
    kwargs = parser.parse_args(args).__dict__.copy()

    # resolve some arguments
    run_shell |= kwargs.pop("shell_mode")
    if run_shell:
        kwargs["cuda_graph_max_bs"] = 1
        kwargs["max_running_req"] = 1
        kwargs["silent_output"] = True

    if kwargs["model_path"].startswith("~"):
        kwargs["model_path"] = os.path.expanduser(kwargs["model_path"])

    if kwargs["model_source"] == "modelscope":
        model_path = kwargs["model_path"]
        if not os.path.isdir(model_path):
            from modelscope import snapshot_download

            ignore_patterns = []
            if kwargs["use_dummy_weight"]:
                ignore_patterns = ["*.bin", "*.safetensors", "*.pt", "*.ckpt"]
            model_path = snapshot_download(model_path, ignore_patterns=ignore_patterns)
            kwargs["model_path"] = model_path
    del kwargs["model_source"]

    if (dtype_str := kwargs["dtype"]) == "auto":
        from minisgl.utils import cached_load_hf_config

        dtype_str = cached_load_hf_config(kwargs["model_path"]).dtype

    DTYPE_MAP = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    kwargs["dtype"] = DTYPE_MAP[dtype_str] if isinstance(dtype_str, str) else dtype_str
    kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])
    del kwargs["tensor_parallel_size"]

    result = ServerArgs(**kwargs)
    logger = init_logger(__name__)
    logger.info(f"Parsed arguments:\n{result}")
    return result, run_shell
