"""計測（ウォームアップ、繰り返し、ピークRSS）。推論のコードからは使わない。"""
from __future__ import annotations

import resource
import statistics
import sys
import time
from typing import Callable, Dict


def time_call(fn: Callable[[], object], warmup: int = 1, repeats: int = 5) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"median": statistics.median(ts), "min": min(ts), "max": max(ts)}


def peak_rss_mb() -> float:
    """プロセス開始からのピークRSS。ru_maxrss は macOS ではバイト、Linux では KiB で返る。"""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
