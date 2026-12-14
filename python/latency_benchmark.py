"""
Phase 4D Experiment 4: Standardized Single-Thread CPU Batch-Size-1 Latency Benchmark.

Enforces identical conditions across all PyTorch models:
  - torch.set_num_threads(1)
  - CPU device
  - Batch size = 1
  - model.eval() + torch.no_grad()
  - Identical warmup_iters and timed_iters
Reports median, mean, p95, p99 latency (in microseconds) and parameter count.
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn


def standardized_cpu_latency_bs1(
    model: nn.Module,
    seq_len: int = 32,
    feature_dim: int = 6,
    warmup_iters: int = 50,
    timed_iters: int = 500,
) -> dict[str, float | int | str]:
    """Measure single-sample (batch_size=1) CPU inference latency in microseconds."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model_cpu = model.to("cpu")
        model_cpu.eval()

        x1 = torch.zeros(1, seq_len, feature_dim, dtype=torch.float32, device="cpu")
        m1 = torch.ones(1, seq_len, feature_dim, dtype=torch.bool, device="cpu")

        total_params = sum(p.numel() for p in model_cpu.parameters())
        param_bytes = sum(p.numel() * p.element_size() for p in model_cpu.parameters())

        latencies_us: list[float] = []
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = model_cpu(x1, m1)

            for _ in range(timed_iters):
                t0 = time.perf_counter()
                _ = model_cpu(x1, m1)
                latencies_us.append((time.perf_counter() - t0) * 1e6)

        arr = np.asarray(latencies_us, dtype=np.float64)
        return {
            "device": "cpu",
            "num_threads": 1,
            "batch_size": 1,
            "seq_len": int(seq_len),
            "warmup_iters": int(warmup_iters),
            "timed_iters": int(timed_iters),
            "total_params": int(total_params),
            "memory_kb": float(param_bytes / 1024.0),
            "median_us": float(np.median(arr)),
            "mean_us": float(np.mean(arr)),
            "p95_us": float(np.quantile(arr, 0.95)),
            "p99_us": float(np.quantile(arr, 0.99)),
        }
    finally:
        torch.set_num_threads(prev_threads)
