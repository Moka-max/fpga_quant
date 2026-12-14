"""
Phase 4B: Reproducible Neural SSM Dataset Pipeline.

Reads FPGA-generated Parquet features, runs audit, builds purged chronological
70% / 15% / 15% splits, fits normalization exclusively on Train valid values,
generates causal sequences (L in {32, 64, 128}), validates zero leakage, and
saves `.npz` + JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from dataset_validator import audit_fpga_parquet, validate_splits_and_sequences
from sequence_generator import FEATURE_COLS, FEATURE_VALID_COLS, SequenceBundle, build_causal_sequences
from target_generator import generate_targets


def fit_train_scaler(df_train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and std exclusively on valid observations in df_train."""
    means = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    stds = np.ones(len(FEATURE_COLS), dtype=np.float64)
    for i, (feat, vcol) in enumerate(zip(FEATURE_COLS, FEATURE_VALID_COLS)):
        valid_vals = df_train.loc[df_train[vcol], feat].to_numpy(dtype=np.float64)
        if len(valid_vals) > 0:
            means[i] = float(np.mean(valid_vals))
            s = float(np.std(valid_vals))
            stds[i] = s if s > 1e-12 else 1.0
    return means, stds


def apply_masked_normalization(
    bundle: SequenceBundle,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Normalize valid entries with Train stats; masked invalid entries become 0.0 (with X_mask=False)."""
    x_norm = np.zeros_like(bundle.X_raw, dtype=np.float32)
    valid = bundle.X_mask
    scaled = (bundle.X_raw - means.reshape(1, 1, -1)) / stds.reshape(1, 1, -1)
    x_norm[valid] = scaled[valid].astype(np.float32)
    return x_norm


def build_ssm_dataset(
    parquet_path: Path,
    out_dir: Path,
    seq_len: int = 32,
    horizon_steps: int = 5,
    neutral_threshold: float = 1e-4,
    min_valid_ratio: float = 0.5,
) -> dict[str, object]:
    """Run full Phase 4B pipeline and persist dataset + validation summary."""
    df_raw = pd.read_parquet(parquet_path)
    audit = audit_fpga_parquet(df_raw)

    n = len(df_raw)
    purge = horizon_steps
    train_end = int(0.70 * n)
    val_start = train_end + purge
    val_end = val_start + int(0.15 * n)
    test_start = val_end + purge

    if test_start >= n:
        raise ValueError(f"Dataset too small (rows={n}) for 70/15/15 split with purge={purge}.")

    df_train_raw = df_raw.iloc[:train_end].copy()
    df_val_raw = df_raw.iloc[val_start:val_end].copy()
    df_test_raw = df_raw.iloc[test_start:].copy()

    # Fit normalization exclusively on training data
    means, stds = fit_train_scaler(df_train_raw)

    # Generate targets strictly inside each purged split (prevents horizon leakage)
    df_train = generate_targets(df_train_raw, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)
    df_val = generate_targets(df_val_raw, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)
    df_test = generate_targets(df_test_raw, horizon_steps=horizon_steps, neutral_threshold=neutral_threshold)

    train_b = build_causal_sequences(df_train, seq_len=seq_len, min_valid_ratio=min_valid_ratio)
    val_b = build_causal_sequences(df_val, seq_len=seq_len, min_valid_ratio=min_valid_ratio)
    test_b = build_causal_sequences(df_test, seq_len=seq_len, min_valid_ratio=min_valid_ratio)

    train_norm = apply_masked_normalization(train_b, means, stds)
    val_norm = apply_masked_normalization(val_b, means, stds)
    test_norm = apply_masked_normalization(test_b, means, stds)

    val_summary = validate_splits_and_sequences(
        train_b, val_b, test_b,
        train_norm, val_norm, test_norm,
        purge_steps=purge,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"ssm_dataset_L{seq_len}_H{horizon_steps}.npz"
    np.savez_compressed(
        npz_path,
        X_train=train_norm, X_train_mask=train_b.X_mask, X_train_int=train_b.X_int,
        y_train_ret=train_b.y_return, y_train_lbl=train_b.y_label, t_train_ns=train_b.timestamps_ns,
        X_val=val_norm, X_val_mask=val_b.X_mask, X_val_int=val_b.X_int,
        y_val_ret=val_b.y_return, y_val_lbl=val_b.y_label, t_val_ns=val_b.timestamps_ns,
        X_test=test_norm, X_test_mask=test_b.X_mask, X_test_int=test_b.X_int,
        y_test_ret=test_b.y_return, y_test_lbl=test_b.y_label, t_test_ns=test_b.timestamps_ns,
        scaler_mean=means, scaler_std=stds,
    )

    summary = {
        "source_parquet": str(parquet_path),
        "seq_len": seq_len,
        "horizon_steps": horizon_steps,
        "neutral_threshold": neutral_threshold,
        "purge_steps": purge,
        "audit": {
            "total_rows": audit.total_rows,
            "valid_feature_rows": audit.valid_feature_rows,
            "invalid_cycles": audit.invalid_cycles,
            "crossed_or_locked_rows": audit.crossed_or_locked_rows,
            "zero_volume_rows": audit.zero_volume_rows,
            "is_monotonic_time": audit.is_monotonic_time,
            "duplicate_timestamps": audit.duplicate_timestamps,
            "t_min_ns": audit.t_min_ns,
            "t_max_ns": audit.t_max_ns,
            "per_feature_invalid_counts": audit.per_feature_invalid_counts,
            "feature_stats": audit.feature_stats,
        },
        "splits": val_summary,
        "npz_path": str(npz_path),
    }

    json_path = out_dir / f"ssm_dataset_L{seq_len}_H{horizon_steps}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4B: Build Neural SSM sequence dataset from FPGA features.")
    parser.add_argument("--parquet", type=Path, default=None, help="Input FPGA Parquet path.")
    parser.add_argument("--seq-len", type=int, default=32, choices=[32, 64, 128], help="Causal sequence length.")
    parser.add_argument("--horizon", type=int, default=5, help="Prediction horizon H in steps.")
    parser.add_argument("--neutral-bps", type=float, default=1.0, help="Neutral threshold in basis points.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    parquet_path = args.parquet or (project_root / "sim" / "fpga_features.parquet")
    out_dir = project_root / "sim" / "ssm_datasets"

    summary = build_ssm_dataset(
        parquet_path=parquet_path,
        out_dir=out_dir,
        seq_len=args.seq_len,
        horizon_steps=args.horizon,
        neutral_threshold=args.neutral_bps * 1e-4,
    )
    print(json.dumps(summary["splits"], indent=2))
    print("Saved:", summary["npz_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
