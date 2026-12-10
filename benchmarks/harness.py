"""Timing, memory and record helpers shared by every benchmark workload.

Adapted from emeans-core's ``benchmarks/harness.py``. Methodology (also in BENCHMARKS.md): warm-up
runs are excluded, then >= 5 timed repeats with ``time.perf_counter_ns``; median, p95, min and
stdev are reported. GPU work is synchronised before a timer stops. Embedding time is never
included: inputs are precomputed vectors.

Memory, from one extra call after the timed ones (tracing slows Python down, so no timed call is
traced): ``peak_traced_mib`` is the peak of Python and numpy allocations during that call above
those alive when it started (``tracemalloc``); native allocations that do not go through Python's or
numpy's allocator, such as faiss's own buffers, are not counted. ``peak_rss_mib`` is the process's
peak resident memory during the timed calls (None where ``/proc/self/statm`` is missing): an upper
bound that includes everything the process holds, not what one call needs.
"""

from __future__ import annotations

import json
import os
import statistics
import threading
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = 3
_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _rss_bytes() -> int | None:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * _PAGE
    except OSError:
        return None


class PeakRSS:
    """Sample resident memory every few milliseconds in a background thread."""

    def __init__(self, interval: float = 0.005) -> None:
        self.interval = interval
        self.baseline: int | None = None
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        value = _rss_bytes()
        if value is not None:
            self.peak = value if self.peak is None else max(self.peak, value)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval)

    def __enter__(self) -> PeakRSS:
        self.baseline = _rss_bytes()
        self.peak = self.baseline
        if self.baseline is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self._sample()


def _torch_if_gpu(device: str) -> Any | None:
    """torch when ``device`` may run on a GPU and one is visible, else None.

    An explicit GPU device ("gpu", "cuda", "rocm") without torch or a visible GPU is an error: timing
    it without synchronising would stop the timer before the GPU work ends."""
    if device == "cpu":
        return None
    try:
        import torch
    except ImportError:
        if device == "auto":
            return None
        raise
    if torch.cuda.is_available():
        return torch
    if device == "auto":
        return None
    msg = f"device={device!r} but torch sees no GPU"
    raise RuntimeError(msg)


def stats_ms(samples_ns: list[int]) -> dict[str, float | int] | None:
    if not samples_ns:
        return None
    ms = sorted(s / 1e6 for s in samples_ns)
    return {
        "median": statistics.median(ms),
        "p95": float(np.percentile(ms, 95)),
        "min": ms[0],
        "stdev": statistics.stdev(ms) if len(ms) > 1 else 0.0,
        "n": len(ms),
    }


def _mib(value: int | None) -> float | None:
    return None if value is None else round(value / 2**20, 1)


def traced_peak(fn: Callable[[], Any], setup: Callable[[], Any] | None = None) -> int:
    """Bytes: the peak of Python/numpy allocations during one call of ``fn``, above those alive before it."""
    if setup is not None:
        setup()
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        result = fn()
        peak = tracemalloc.get_traced_memory()[1] - before
        del result
    finally:
        if started:
            tracemalloc.stop()
    return peak


def measure(
    fn: Callable[[], Any],
    *,
    device: str,
    warmup: int,
    repeats: int,
    setup: Callable[[], Any] | None = None,
    compute_ns: Callable[[Any], int | None] | None = None,
    trace_memory: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Run ``fn`` warm-up + repeat times; return the last result and timing/memory statistics.

    ``setup``, when given, runs before every call (warm-up and the memory call included), outside the
    timer, so state a call leaves behind does not carry into the next one. With ``trace_memory``, one
    more call after the timed ones measures traced allocations (see the module docstring)."""
    torch = _torch_if_gpu(device)
    for _ in range(warmup):
        if setup is not None:
            setup()
        fn()
    if torch is not None:
        torch.cuda.synchronize()
    end_to_end: list[int] = []
    compute: list[int] = []
    peak_rss: int | None = None
    peak_vram = 0
    result = None
    for _ in range(repeats):
        if setup is not None:
            setup()
        result = None
        if torch is not None:
            torch.cuda.reset_peak_memory_stats()
        with PeakRSS() as rss:
            start = time.perf_counter_ns()
            result = fn()
            if torch is not None:
                torch.cuda.synchronize()
            end_to_end.append(time.perf_counter_ns() - start)
        if rss.peak is not None:
            peak_rss = rss.peak if peak_rss is None else max(peak_rss, rss.peak)
        if torch is not None:
            peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated()))
        if compute_ns is not None:
            value = compute_ns(result)
            if value is not None:
                compute.append(int(value))
    traced = None
    if trace_memory:
        kept = result
        result = None  # the last result is not part of the traced call's baseline growth
        traced = traced_peak(fn, setup)
        result = kept
    timing = {
        "warmup": warmup,
        "repeats": repeats,
        "end_to_end_ms": stats_ms(end_to_end),
        "compute_ms": stats_ms(compute),
        "embedding_included": False,
    }
    memory = {
        "peak_traced_mib": _mib(traced),
        "peak_rss_mib": _mib(peak_rss),
        "peak_vram_mib": _mib(peak_vram) if torch is not None else None,
    }
    return result, {"timing": timing, "memory": memory}


def default_output(alias: str) -> Path:
    day = time.strftime("%Y-%m-%d", time.gmtime())
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in alias)
    return Path(__file__).parent / "results" / f"{day}_{safe}.jsonl"


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": SCHEMA, **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)
