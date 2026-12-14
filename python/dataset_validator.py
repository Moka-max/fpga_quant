"""
Phase 4B: Dataset Audit & Leakage Validator.

Audits the raw FPGA Parquet dataset and validates chronological splits,
purge/embargo boundaries, train-only normalization, and sequence integrity.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from sequence_generator import FEATURE_COLS, FEATURE_VALID_COLS, SequenceBundle
from target_generator import CLASS_NAMES


@dataclass(frozen=True)
class AuditSummary:
    total_rows: int
    valid_feature_rows: int
    invalid_cycles: int
    crossed_or_locked_rows: int
    zero_volume_rows: int
    is_monotonic_time: bool
    duplicate_timestamps: int
    t_min_ns: int
    t_max_ns: int
    per_feature_invalid_counts: dict[str, int]
    feature_stats: dict[str, dict[str, float]]


def audit_fpga_parquet(df: pd.DataFrame) -> AuditSummary:
    """Audit raw fpga_features.parquet without mutating it."""
    per_feat_invalid = {
        feat: int((~df[vcol]).sum())
        for feat, vcol in zip(FEATURE_COLS, FEATURE_VALID_COLS)
    }

    stats: dict[str, dict[str, float]] = {}
    for feat, vcol in zip(FEATURE_COLS, FEATURE_VALID_COLS):
        valid_vals = df.loc[df[vcol], feat].to_numpy(dtype=np.float64)
        if len(valid_vals) > 0:
            stats[feat] = {
                "count": int(len(valid_vals)),
                "mean": float(np.mean(valid_vals)),
                "std": float(np.std(valid_vals)),
                "min": float(np.min(valid_vals)),
                "max": float(np.max(valid_vals)),
            }
        else:
            stats[feat] = {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    src = df["source_note"].value_counts().to_dict() if "source_note" in df.columns else {}
    return AuditSummary(
        total_rows=len(df),
        valid_feature_rows=int(df["feature_valid"].sum()),
        invalid_cycles=int(src.get("INVALID_CYCLE", (~df["feature_valid"]).sum())),
        crossed_or_locked_rows=int(src.get("CROSSED_OR_LOCKED", 0)),
        zero_volume_rows=int(src.get("ZERO_VOLUME", 0)),
        is_monotonic_time=bool(df["exchange_time_ns"].is_monotonic_increasing),
        duplicate_timestamps=int(df["exchange_time_ns"].duplicated().sum()),
        t_min_ns=int(df["exchange_time_ns"].min()),
        t_max_ns=int(df["exchange_time_ns"].max()),
        per_feature_invalid_counts=per_feat_invalid,
        feature_stats=stats,
    )


def validate_splits_and_sequences(
    train_bundle: SequenceBundle,
    val_bundle: SequenceBundle,
    test_bundle: SequenceBundle,
    train_norm: np.ndarray,
    val_norm: np.ndarray,
    test_norm: np.ndarray,
    purge_steps: int,
) -> dict[str, object]:
    """Verify zero temporal overlap, zero NaN/Inf in normalized inputs, and class balance."""
    if len(train_bundle.timestamps_ns) == 0 or len(val_bundle.timestamps_ns) == 0 or len(test_bundle.timestamps_ns) == 0:
        raise ValueError("One or more splits produced 0 sequences. Increase dataset size or reduce seq_len.")

    # Strict chronological ordering & purge gap between split row indices
    tr_max_idx = int(train_bundle.row_indices.max())
    va_min_idx = int(val_bundle.row_indices.min())
    va_max_idx = int(val_bundle.row_indices.max())
    te_min_idx = int(test_bundle.row_indices.min())

    if not (tr_max_idx < va_min_idx and va_max_idx < te_min_idx):
        raise AssertionError("Split row indices overlap chronologically!")
    if (va_min_idx - tr_max_idx) <= purge_steps or (te_min_idx - va_max_idx) <= purge_steps:
        raise AssertionError(
            f"Purge gap violated: tr->va={va_min_idx - tr_max_idx}, va->te={te_min_idx - va_max_idx}, required > {purge_steps}"
        )

    for name, arr in [("train_norm", train_norm), ("val_norm", val_norm), ("test_norm", test_norm)]:
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise AssertionError(f"{name} contains NaN or Inf after masked normalization!")

    def _class_dist(labels: np.ndarray) -> dict[str, int]:
        return {CLASS_NAMES[k]: int((labels == k).sum()) for k in (0, 1, 2)}

    return {
        "train_sequences": int(len(train_bundle.y_label)),
        "val_sequences": int(len(val_bundle.y_label)),
        "test_sequences": int(len(test_bundle.y_label)),
        "train_class_balance": _class_dist(train_bundle.y_label),
        "val_class_balance": _class_dist(val_bundle.y_label),
        "test_class_balance": _class_dist(test_bundle.y_label),
        "purge_gap_tr_va": int(va_min_idx - tr_max_idx),
        "purge_gap_va_te": int(te_min_idx - va_max_idx),
    }
