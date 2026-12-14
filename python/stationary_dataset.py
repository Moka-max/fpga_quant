"""
Phase 4D Experiment 2: Stationary Cross-Session Dataset Pipeline.

Preserves chronological session separation (2026-11-26 Train/Val -> 2026-11-27 Test),
computes stationary features independently per split/session, fits normalization
and class weights exclusively on Train data, and builds causal sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from session_dataset_loader import verify_session_separation
from stationary_features import STATIONARY_FEATURE_NAMES, compute_stationary_features
from target_generator import generate_targets


@dataclass(frozen=True)
class StationaryCrossSessionData:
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
    class_weights: np.ndarray
    metadata: dict[str, object]


def _build_split_sequences(
    df_split: pd.DataFrame,
    seq_len: int,
    horizon_steps: int,
    neutral_threshold: float,
    min_valid_ratio: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df_t = generate_targets(df_split, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)
    feats, mask = compute_stationary_features(df_t)
    t_valid = df_t["target_valid"].to_numpy(dtype=bool)
    t_ret = df_t["target_return"].to_numpy(dtype=np.float64)
    t_lbl = df_t["target_label"].to_numpy(dtype=np.int64)

    xs, ms, yrs, yls = [], [], [], []
    for t in range(seq_len - 1, len(df_t)):
        if not t_valid[t]:
            continue
        start = t - seq_len + 1
        wm = mask[start : t + 1]
        if float(wm.mean()) < min_valid_ratio:
            continue
        xs.append(feats[start : t + 1])
        ms.append(wm)
        yrs.append(t_ret[t])
        yls.append(t_lbl[t])

    return (
        np.stack(xs, axis=0),
        np.stack(ms, axis=0),
        np.asarray(yrs, dtype=np.float64),
        np.asarray(yls, dtype=np.int64),
    )


def _fit_scaler(x_raw: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros(6, dtype=np.float64)
    stds = np.ones(6, dtype=np.float64)
    for j in range(6):
        vals = x_raw[:, :, j][m[:, :, j]]
        if len(vals) > 0:
            means[j] = float(np.mean(vals))
            s = float(np.std(vals))
            stds[j] = s if s > 1e-12 else 1.0
    return means, stds


def _normalize(x_raw: np.ndarray, m: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x_raw, dtype=np.float32)
    scaled = (x_raw - means.reshape(1, 1, 6)) / stds.reshape(1, 1, 6)
    out[m] = scaled[m].astype(np.float32)
    return out


def load_stationary_cross_session(
    session1_parquet: Path,
    session2_parquet: Path,
    seq_len: int = 32,
    horizon_steps: int = 5,
    neutral_threshold: float = 5e-6,
    train_frac: float = 0.80,
) -> StationaryCrossSessionData:
    df_s1 = pd.read_parquet(session1_parquet)
    df_s2 = pd.read_parquet(session2_parquet)
    verify_session_separation(df_s1, df_s2)

    n1 = len(df_s1)
    tr_end = int(train_frac * n1)
    va_start = tr_end + horizon_steps

    df_tr = df_s1.iloc[:tr_end].copy()
    df_va = df_s1.iloc[va_start:].copy()
    df_te = df_s2.copy()

    x_tr_raw, m_tr, y_tr_ret, y_tr_lbl = _build_split_sequences(df_tr, seq_len, horizon_steps, neutral_threshold)
    x_va_raw, m_va, y_va_ret, y_va_lbl = _build_split_sequences(df_va, seq_len, horizon_steps, neutral_threshold)
    x_te_raw, m_te, y_te_ret, y_te_lbl = _build_split_sequences(df_te, seq_len, horizon_steps, neutral_threshold)

    # Fit scaler strictly on Train valid values
    means, stds = _fit_scaler(x_tr_raw, m_tr)
    x_tr = _normalize(x_tr_raw, m_tr, means, stds)
    x_va = _normalize(x_va_raw, m_va, means, stds)
    x_te = _normalize(x_te_raw, m_te, means, stds)

    # Training-only inverse-frequency class weights: N / (K * N_c)
    counts = np.bincount(y_tr_lbl, minlength=3).astype(np.float64)
    class_weights = (len(y_tr_lbl) / (3.0 * np.maximum(counts, 1.0))).astype(np.float32)

    return StationaryCrossSessionData(
        X_train=x_tr, M_train=m_tr, y_train_ret=y_tr_ret, y_train_lbl=y_tr_lbl,
        X_val=x_va, M_val=m_va, y_val_ret=y_va_ret, y_val_lbl=y_va_lbl,
        X_test=x_te, M_test=m_te, y_test_ret=y_te_ret, y_test_lbl=y_te_lbl,
        scaler_mean=means,
        scaler_std=stds,
        class_weights=class_weights,
        metadata={
            "feature_names": STATIONARY_FEATURE_NAMES,
            "train_sequences": int(len(y_tr_lbl)),
            "val_sequences": int(len(y_va_lbl)),
            "test_sequences": int(len(y_te_lbl)),
            "train_class_counts": [int(c) for c in counts],
            "class_weights": [float(w) for w in class_weights],
            "seq_len": seq_len,
            "horizon_steps": horizon_steps,
            "neutral_threshold": neutral_threshold,
        },
    )
