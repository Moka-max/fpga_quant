"""
Phase 4D: Session-Aware Cross-Day Dataset Loader.

Loads multiple independent FPGA-feature Parquet sessions without concatenating
across session boundaries during windowing or target generation.
  - Session 1 (e.g., 2026-11-26): Train (first 80%) + Purge (H) + Val (last 20%)
  - Session 2 (e.g., 2026-11-27): 100% Out-of-Sample Cross-Session Test
Normalization (mean, std) is fitted exclusively on Session 1 Train valid rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sequence_generator import SequenceBundle, build_causal_sequences
from ssm_dataset import apply_masked_normalization, fit_train_scaler
from target_generator import generate_targets


@dataclass(frozen=True)
class CrossSessionData:
    X_train: np.ndarray
    M_train: np.ndarray
    y_train_ret: np.ndarray
    y_train_lbl: np.ndarray
    X_val: np.ndarray
    M_val: np.ndarray
    y_val_ret: np.ndarray
    y_val_lbl: np.ndarray
    X_test: np.ndarray
    M_test: np.ndarray
    y_test_ret: np.ndarray
    y_test_lbl: np.ndarray
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    metadata: dict[str, object]


def verify_session_separation(df1: pd.DataFrame, df2: pd.DataFrame) -> None:
    """Verify monotonic ordering within each session and zero timestamp overlap across sessions."""
    if not df1["exchange_time_ns"].is_monotonic_increasing:
        raise AssertionError("Session 1 exchange_time_ns is not monotonically increasing.")
    if not df2["exchange_time_ns"].is_monotonic_increasing:
        raise AssertionError("Session 2 exchange_time_ns is not monotonically increasing.")

    t1 = set(df1["exchange_time_ns"].tolist())
    t2 = set(df2["exchange_time_ns"].tolist())
    overlap = len(t1 & t2)
    if overlap > 0:
        raise AssertionError(f"Detected {overlap} overlapping exchange_time_ns timestamps across sessions!")
    if int(df1["exchange_time_ns"].max()) >= int(df2["exchange_time_ns"].min()):
        raise AssertionError("Session 1 end timestamp is not strictly before Session 2 start timestamp.")


def load_cross_session_data(
    session1_parquet: Path,
    session2_parquet: Path,
    seq_len: int = 32,
    horizon_steps: int = 5,
    neutral_threshold: float = 5e-6,
    train_frac: float = 0.80,
) -> CrossSessionData:
    """Load Session 1 (Train/Val) and Session 2 (Test) without crossing session boundaries."""
    df_s1 = pd.read_parquet(session1_parquet)
    df_s2 = pd.read_parquet(session2_parquet)
    verify_session_separation(df_s1, df_s2)

    n1 = len(df_s1)
    tr_end = int(train_frac * n1)
    va_start = tr_end + horizon_steps
    if va_start + seq_len >= n1:
        raise ValueError("Session 1 too short for Train/Val split with purge and seq_len.")

    df_tr_raw = df_s1.iloc[:tr_end].copy()
    df_va_raw = df_s1.iloc[va_start:].copy()
    df_te_raw = df_s2.copy()

    # Fit scaler strictly on Session 1 Train valid rows
    means, stds = fit_train_scaler(df_tr_raw)

    # Generate targets & sequences independently per split/session
    df_tr = generate_targets(df_tr_raw, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)
    df_va = generate_targets(df_va_raw, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)
    df_te = generate_targets(df_te_raw, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)

    b_tr: SequenceBundle = build_causal_sequences(df_tr, seq_len=seq_len)
    b_va: SequenceBundle = build_causal_sequences(df_va, seq_len=seq_len)
    b_te: SequenceBundle = build_causal_sequences(df_te, seq_len=seq_len)

    x_tr = apply_masked_normalization(b_tr, means, stds)
    x_va = apply_masked_normalization(b_va, means, stds)
    x_te = apply_masked_normalization(b_te, means, stds)

    return CrossSessionData(
        X_train=x_tr, M_train=b_tr.X_mask, y_train_ret=b_tr.y_return, y_train_lbl=b_tr.y_label,
        X_val=x_va, M_val=b_va.X_mask, y_val_ret=b_va.y_return, y_val_lbl=b_va.y_label,
        X_test=x_te, M_test=b_te.X_mask, y_test_ret=b_te.y_return, y_test_lbl=b_te.y_label,
        scaler_mean=means,
        scaler_std=stds,
        metadata={
            "session1_rows": len(df_s1),
            "session2_rows": len(df_s2),
            "train_sequences": len(b_tr.y_label),
            "val_sequences": len(b_va.y_label),
            "test_sequences": len(b_te.y_label),
            "seq_len": seq_len,
            "horizon_steps": horizon_steps,
            "neutral_threshold": neutral_threshold,
        },
    )
