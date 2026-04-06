from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# Default path for the shared metrics file written by the scheduler process.
_METRICS_FILE = os.path.join(tempfile.gettempdir(), "minisgl_scheduler_metrics.json")


def get_metrics_file_path() -> str:
    """Return the path used for inter-process metrics sharing."""
    return _METRICS_FILE


@dataclass
class RequestTiming:
    """Per-request timing data collected during inference."""

    uid: int
    prefill_start_s: float = 0.0
    prefill_end_s: float = 0.0
    decode_start_s: float = 0.0
    decode_end_s: float = 0.0
    decode_tokens_generated: int = 0
    finished: bool = False

    @property
    def prefill_time_s(self) -> float:
        return self.prefill_end_s - self.prefill_start_s

    @property
    def decode_time_s(self) -> float:
        return self.decode_end_s - self.decode_start_s

    @property
    def decode_tokens_per_second(self) -> float:
        dt = self.decode_time_s
        if dt <= 0 or self.decode_tokens_generated <= 0:
            return 0.0
        return self.decode_tokens_generated / dt

    def to_dict(self) -> Dict[str, Any]:
        return {
            "uid": self.uid,
            "prefill_time_s": round(self.prefill_time_s, 6),
            "decode_time_s": round(self.decode_time_s, 6),
            "decode_tokens_generated": self.decode_tokens_generated,
            "decode_tokens_per_second": round(self.decode_tokens_per_second, 2),
            "finished": self.finished,
        }


class SchedulerMetrics:
    """Metrics collector that lives in the scheduler process.

    Collects per-request timing, budget summaries, and GPU-side stats.
    Periodically writes a snapshot to a shared JSON file that the API
    server can read via ``/metrics``.
    """

    def __init__(self, metrics_file: str | None = None) -> None:
        self._total_requests_processed: int = 0
        self._total_tokens_generated: int = 0
        self._total_decode_time_s: float = 0.0
        self._prefill_time_samples: List[float] = []
        self._decode_tps_samples: List[float] = []
        self._request_timings: Dict[int, RequestTiming] = {}
        self._completed_timings: List[RequestTiming] = []
        self._kv_cache_per_layer: List[Dict[str, Any]] = []
        self._budget_summaries: List[List[Dict[str, Any]]] = []
        self._gpu_memory_allocated_bytes: int = 0
        self._gpu_memory_reserved_bytes: int = 0
        self._data_lock = threading.Lock()
        self._metrics_file = metrics_file or _METRICS_FILE

    # ------------------------------------------------------------------
    # Per-request lifecycle
    # ------------------------------------------------------------------

    def on_prefill_start(self, uid: int) -> None:
        t = time.time()
        with self._data_lock:
            if uid not in self._request_timings:
                self._request_timings[uid] = RequestTiming(uid=uid)
            self._request_timings[uid].prefill_start_s = t

    def on_prefill_end(self, uid: int) -> None:
        t = time.time()
        with self._data_lock:
            timing = self._request_timings.get(uid)
            if timing is not None:
                timing.prefill_end_s = t

    def on_decode_start(self, uid: int) -> None:
        t = time.time()
        with self._data_lock:
            if uid not in self._request_timings:
                self._request_timings[uid] = RequestTiming(uid=uid)
            self._request_timings[uid].decode_start_s = t

    def on_decode_token(self, uid: int) -> None:
        with self._data_lock:
            timing = self._request_timings.get(uid)
            if timing is not None:
                timing.decode_tokens_generated += 1

    def on_request_finish(self, uid: int) -> None:
        t = time.time()
        with self._data_lock:
            timing = self._request_timings.pop(uid, None)
            if timing is not None:
                timing.decode_end_s = t
                timing.finished = True
                self._total_requests_processed += 1
                self._total_tokens_generated += timing.decode_tokens_generated
                self._total_decode_time_s += timing.decode_time_s
                if timing.prefill_time_s > 0:
                    self._prefill_time_samples.append(timing.prefill_time_s)
                if timing.decode_tokens_per_second > 0:
                    self._decode_tps_samples.append(timing.decode_tokens_per_second)
                self._completed_timings.append(timing)
                if len(self._completed_timings) > 100:
                    self._completed_timings = self._completed_timings[-100:]

    # ------------------------------------------------------------------
    # Budget / KV-cache info
    # ------------------------------------------------------------------

    def set_kv_cache_per_layer(self, info: List[Dict[str, Any]]) -> None:
        with self._data_lock:
            self._kv_cache_per_layer = info

    def add_budget_summary(self, summary: List[Dict[str, Any]]) -> None:
        with self._data_lock:
            self._budget_summaries.append(summary)
            if len(self._budget_summaries) > 50:
                self._budget_summaries = self._budget_summaries[-50:]

    def update_gpu_memory(self) -> None:
        """Read current GPU memory stats (call from scheduler process)."""
        try:
            import torch

            self._gpu_memory_allocated_bytes = torch.cuda.memory_allocated()
            self._gpu_memory_reserved_bytes = torch.cuda.memory_reserved()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Build snapshot and write to shared file
    # ------------------------------------------------------------------

    def flush_to_file(self) -> None:
        """Write a metrics snapshot to the shared JSON file (atomic replace)."""
        self.update_gpu_memory()
        snapshot = self._build_snapshot()
        try:
            tmp_path = self._metrics_file + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(snapshot, f)
            os.replace(tmp_path, self._metrics_file)
        except Exception:
            pass

    def _build_snapshot(self) -> Dict[str, Any]:
        with self._data_lock:
            snapshot: Dict[str, Any] = {
                "gpu_memory_allocated_bytes": self._gpu_memory_allocated_bytes,
                "gpu_memory_reserved_bytes": self._gpu_memory_reserved_bytes,
                "total_requests_processed": self._total_requests_processed,
                "total_tokens_generated": self._total_tokens_generated,
            }

            # Running average decode throughput
            if self._decode_tps_samples:
                recent = self._decode_tps_samples[-200:]
                snapshot["avg_decode_tokens_per_second"] = round(
                    sum(recent) / len(recent), 2
                )
            else:
                snapshot["avg_decode_tokens_per_second"] = 0.0

            # Prefill time stats
            if self._prefill_time_samples:
                recent_pf = self._prefill_time_samples[-200:]
                snapshot["avg_prefill_time_s"] = round(
                    sum(recent_pf) / len(recent_pf), 6
                )
            else:
                snapshot["avg_prefill_time_s"] = 0.0

            snapshot["kv_cache_usage_per_layer"] = list(self._kv_cache_per_layer)

            if self._budget_summaries:
                snapshot["latest_budget_summary"] = self._budget_summaries[-1]
            else:
                snapshot["latest_budget_summary"] = []

            active_timings = [t.to_dict() for t in self._request_timings.values()]
            snapshot["active_request_timings"] = active_timings

            completed = [t.to_dict() for t in self._completed_timings[-20:]]
            snapshot["recent_completed_timings"] = completed

            return snapshot


class FrontendMetrics:
    """Metrics collector that lives in the API server (frontend) process.

    Tracks request-level metrics observable from the HTTP side and reads
    the shared file written by ``SchedulerMetrics`` for GPU / KV cache data.
    """

    def __init__(self, metrics_file: str | None = None) -> None:
        self._total_requests: int = 0
        self._total_chunks: int = 0
        self._total_time_s: float = 0.0
        self._ttft_samples: List[float] = []
        self._chunk_rate_samples: List[float] = []
        self._lock = threading.Lock()
        self._metrics_file = metrics_file or _METRICS_FILE

    def on_request_complete(
        self,
        ttft_s: float | None,
        output_chunks: int,
        total_time_s: float,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._total_chunks += output_chunks
            self._total_time_s += total_time_s
            if ttft_s is not None and ttft_s > 0:
                self._ttft_samples.append(ttft_s)
            if total_time_s > 0 and output_chunks > 0:
                self._chunk_rate_samples.append(output_chunks / total_time_s)

    def get_metrics_snapshot(self) -> Dict[str, Any]:
        """Build a JSON-serialisable metrics snapshot.

        Merges frontend-side stats with the scheduler-side shared file.
        """
        snapshot: Dict[str, Any] = {}

        # Read scheduler-side data from the shared file
        scheduler_data = self._read_scheduler_metrics()
        if scheduler_data is not None:
            snapshot.update(scheduler_data)

        with self._lock:
            snapshot["frontend_total_requests"] = self._total_requests
            snapshot["frontend_total_chunks"] = self._total_chunks

            if self._ttft_samples:
                recent = self._ttft_samples[-200:]
                snapshot["avg_ttft_s"] = round(sum(recent) / len(recent), 6)
            else:
                snapshot["avg_ttft_s"] = 0.0

            if self._chunk_rate_samples:
                recent = self._chunk_rate_samples[-200:]
                snapshot["frontend_avg_chunks_per_second"] = round(
                    sum(recent) / len(recent), 2
                )
            else:
                snapshot["frontend_avg_chunks_per_second"] = 0.0

        return snapshot

    def _read_scheduler_metrics(self) -> Dict[str, Any] | None:
        try:
            with open(self._metrics_file, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
