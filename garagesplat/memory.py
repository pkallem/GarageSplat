"""Live memory governor.

There is no fixed budget: every expensive stage asks how much memory is free *now*,
so the app scales itself up on an idle machine and down on a busy one.
"""
from __future__ import annotations

import gc
import sys
import threading
import time
from dataclasses import dataclass

import psutil

GB = 1024**3


def available_gb() -> float:
    return psutil.virtual_memory().available / GB


def budget_gb() -> float:
    """Memory we may use without pushing other apps into swap (keeps 15% of RAM, min 2 GB)."""
    reserve = max(2.0, 0.15 * psutil.virtual_memory().total / GB)
    return max(0.0, available_gb() - reserve)


def release() -> None:
    """Drop Python garbage and the Metal allocator caches of whichever framework is loaded."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.clear_cache()


def _footprint_gb() -> float:
    """RSS plus Metal buffers, which macOS does not fully attribute to RSS (upper estimate)."""
    total = psutil.Process().memory_info().rss
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "mps") and torch.backends.mps.is_available():
        total += torch.mps.driver_allocated_memory()
    mx = sys.modules.get("mlx.core")
    if mx is not None and hasattr(mx, "get_active_memory"):
        total += mx.get_active_memory() + mx.get_cache_memory()
    return total / GB


@dataclass
class Peak:
    process_gb: float = 0.0
    min_available_gb: float = float("inf")
    swap_growth_gb: float = 0.0


class Monitor:
    """Background sampler: `with Monitor() as m: ...; m.peak`."""

    def __init__(self, interval: float = 0.1):
        self.interval, self.peak = interval, Peak()
        self._stop = threading.Event()

    def _sample(self) -> None:
        self.peak.process_gb = max(self.peak.process_gb, _footprint_gb())
        self.peak.min_available_gb = min(self.peak.min_available_gb, available_gb())
        self.peak.swap_growth_gb = max(self.peak.swap_growth_gb, psutil.swap_memory().used / GB - self._swap0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval)

    def __enter__(self) -> "Monitor":
        self._swap0 = psutil.swap_memory().used / GB
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()
