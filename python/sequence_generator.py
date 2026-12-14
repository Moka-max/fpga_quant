"""
Phase 4B: Causal Sequence Generator for Neural State Space Models.

Builds fixed-length causal windows (L in {32, 64, 128}) from the 6 FPGA features:
    [obi, wobi, mid_price, spread, microprice, momentum]
Invalid feature observations are explicitly masked to NaN in `X_raw` and
tracked via a companion boolean `X_mask` (never silently replaced with arbitrary zeros).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "obi",
    "wobi",
    "mid_price",
    "spread",
    "microprice",
    "momentum",
]

FEATURE_VALID_COLS = [
    "obi_valid",
    "wobi_valid",
    "mid_valid",
    "spread_valid",
    "microprice_valid",
    "momentum_valid",
]

INT_SOURCE_COLS = [
    "obi_q2_16",
    "wobi_q2_16",
    "mid_paise",
    "spread_paise",
    "microprice_paise",
    "momentum_paise",
]


@dataclass(frozen=True)
class SequenceBundle:
    X_raw: np.ndarray        # (N, L, 6) float64 with NaN where invalid
    X_mask: np.ndarray       # (N, L, 6) bool (True = valid observation)
    X_int: np.ndarray        # (N, L, 6) int64 (preserved FPGA integer values)
    y_return: np.ndarray     # (N,) float64
    y_label: np.ndarray      # (N,) int64 (0=DOWN, 1=NEUTRAL, 2=UP)
    timestamps_ns: np.ndarray  # (N,) int64 (end-of-window exchange_time_ns)
    row_indices: np.ndarray  # (N,) int64 (original DataFrame index of target t)


def extract_masked_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (values_nan_masked, valid_mask, raw_int_values) of shape (T, 6)."""
    vals = df[FEATURE_COLS].to_numpy(dtype=np.float64).copy()
    mask = df[FEATURE_VALID_COLS].to_numpy(dtype=bool).copy()
    int_vals = df[INT_SOURCE_COLS].to_numpy(dtype=np.int64).copy()

    # Explicitly mask invalid observations to NaN (never leave 0.0 as valid)
    vals[~mask] = np.nan
    return vals, mask, int_vals


def build_causal_sequences(
    df: pd.DataFrame,
    seq_len: int = 32,
    min_valid_ratio: float = 0.5,
) -> SequenceBundle:
    """Construct causal windows [t - seq_len + 1 .. t] for targets at t."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")

    vals, mask, int_vals = extract_masked_features(df)
    target_valid = df["target_valid"].to_numpy(dtype=bool)
    target_ret = df["target_return"].to_numpy(dtype=np.float64)
    target_lbl = df["target_label"].to_numpy(dtype=np.int64)
    ts = df["exchange_time_ns"].to_numpy(dtype=np.int64)
    snap_idx = df["snapshot_index"].to_numpy(dtype=np.int64)

    x_raw_list, x_mask_list, x_int_list = [], [], []
    y_ret_list, y_lbl_list, ts_list, idx_list = [], [], [], []

    for t in range(seq_len - 1, len(df)):
        if not target_valid[t]:
            continue
        start = t - seq_len + 1
        win_mask = mask[start : t + 1]
        if float(win_mask.mean()) < min_valid_ratio:
            continue

        x_raw_list.append(vals[start : t + 1])
        x_mask_list.append(win_mask)
        x_int_list.append(int_vals[start : t + 1])
        y_ret_list.append(target_ret[t])
        y_lbl_list.append(target_lbl[t])
        ts_list.append(ts[t])
        idx_list.append(snap_idx[t])

    if not x_raw_list:
        return SequenceBundle(
            X_raw=np.empty((0, seq_len, 6), dtype=np.float64),
            X_mask=np.empty((0, seq_len, 6), dtype=bool),
            X_int=np.empty((0, seq_len, 6), dtype=np.int64),
            y_return=np.empty((0,), dtype=np.float64),
            y_label=np.empty((0,), dtype=np.int64),
            timestamps_ns=np.empty((0,), dtype=np.int64),
            row_indices=np.empty((0,), dtype=np.int64),
        )

    return SequenceBundle(
        X_raw=np.stack(x_raw_list, axis=0),
        X_mask=np.stack(x_mask_list, axis=0),
        X_int=np.stack(x_int_list, axis=0),
        y_return=np.asarray(y_ret_list, dtype=np.float64),
        y_label=np.asarray(y_lbl_list, dtype=np.int64),
        timestamps_ns=np.asarray(ts_list, dtype=np.int64),
        row_indices=np.asarray(idx_list, dtype=np.int64),
    )
