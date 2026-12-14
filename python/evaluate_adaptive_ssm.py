"""
Phase 4D: Evaluation Suite for Adaptive Neural SSM.

Reuses Phase 4C metric helpers without modifying Phase 4C files, and adds:
  - Volatility-regime breakdown (Low / Normal / High realized sequence volatility)
  - Chronological sub-period stability (early / mid / late test slices)
  - Inference latency (ms/sample), throughput (samples/sec), parameter count, memory (KB)
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn

from evaluate_classical_ssm import (
    compute_classification_metrics,
    compute_regression_metrics,
)


def measure_model_footprint(model: nn.Module) -> dict[str, float | int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "memory_kb": float((param_bytes + buffer_bytes) / 1024.0),
    }


def benchmark_inference(
    model: nn.Module,
    X: np.ndarray,
    M: np.ndarray,
    warmup_runs: int = 5,
    timed_runs: int = 20,
) -> dict[str, float]:
    """Measure CPU inference latency (ms/batch and us/sample) and throughput."""
    model.eval()
    tx = torch.from_numpy(X).float()
    tm = torch.from_numpy(M)
    n_samples = len(X)

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(tx, tm)

        t0 = time.perf_counter()
        for _ in range(timed_runs):
            _ = model(tx, tm)
        elapsed = time.perf_counter() - t0

    avg_batch_s = elapsed / max(1, timed_runs)
    return {
        "num_samples": int(n_samples),
        "batch_latency_ms": float(avg_batch_s * 1000.0),
        "per_sample_latency_us": float((avg_batch_s / max(1, n_samples)) * 1e6),
        "throughput_samples_per_sec": float(n_samples / max(1e-9, avg_batch_s)),
    }


def evaluate_by_volatility_regime(
    X: np.ndarray,
    M: np.ndarray,
    y_ret: np.ndarray,
    y_lbl: np.ndarray,
    pred_ret: np.ndarray,
    pred_lbl: np.ndarray,
) -> dict[str, object]:
    """Partition sequences into Low / Normal / High volatility using sequence mid-price std."""
    # Feature index 2 is mid_price (z-scored); compute per-sequence std over valid entries
    mid_vals = X[:, :, 2]
    mid_mask = M[:, :, 2]
    vol = np.zeros(len(X), dtype=np.float64)
    for i in range(len(X)):
        v = mid_vals[i][mid_mask[i]]
        vol[i] = float(np.std(v)) if len(v) > 1 else 0.0

    q33, q67 = np.quantile(vol, [0.33, 0.67])
    regimes = {
        "LOW_VOL": vol <= q33,
        "NORMAL_VOL": (vol > q33) & (vol <= q67),
        "HIGH_VOL": vol > q67,
    }
    out: dict[str, object] = {}
    for name, idx in regimes.items():
        if int(idx.sum()) == 0:
            continue
        out[name] = {
            "count": int(idx.sum()),
            "regression": compute_regression_metrics(y_ret[idx], pred_ret[idx]),
            "classification": compute_classification_metrics(y_lbl[idx], pred_lbl[idx]),
        }
    return out


def evaluate_chronological_slices(
    y_ret: np.ndarray,
    y_lbl: np.ndarray,
    pred_ret: np.ndarray,
    pred_lbl: np.ndarray,
    num_slices: int = 3,
) -> dict[str, object]:
    """Evaluate stability across early / mid / late chronological test slices."""
    n = len(y_ret)
    step = max(1, n // num_slices)
    out: dict[str, object] = {}
    for s in range(num_slices):
        lo = s * step
        hi = n if s == num_slices - 1 else min(n, (s + 1) * step)
        if lo >= hi:
            continue
        out[f"slice_{s+1}"] = {
            "count": int(hi - lo),
            "regression": compute_regression_metrics(y_ret[lo:hi], pred_ret[lo:hi]),
            "classification": compute_classification_metrics(y_lbl[lo:hi], pred_lbl[lo:hi]),
        }
    return out
