"""
Phase 4D Experiment 2: Stationary Microstructure Feature Engineering.

Replaces non-stationary absolute price levels with causal, scale-invariant
basis-point (bps) microstructure features:
  1. obi                  (unchanged)
  2. wobi                 (unchanged)
  3. mid_ret_bps          ((mid[t] - mid[t-1]) / mid[t-1] * 10000)
  4. spread_bps           (spread[t] / mid[t] * 10000)
  5. microprice_bias_bps  ((microprice[t] - mid[t]) / mid[t] * 10000)
  6. momentum_bps         (momentum[t] / mid[t] * 10000)

Invalid/warmup observations are explicitly masked to NaN with a companion
boolean validity mask (never replaced with valid zeros).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATIONARY_FEATURE_NAMES = [
    "obi",
    "wobi",
    "mid_ret_bps",
    "spread_bps",
    "microprice_bias_bps",
    "momentum_bps",
]


def compute_stationary_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal (T, 6) NaN-masked stationary features and (T, 6) boolean mask."""
    n = len(df)
    feats = np.full((n, 6), np.nan, dtype=np.float64)
    mask = np.zeros((n, 6), dtype=bool)

    obi = df["obi"].to_numpy(dtype=np.float64)
    obi_v = df["obi_valid"].to_numpy(dtype=bool)

    wobi = df["wobi"].to_numpy(dtype=np.float64)
    wobi_v = df["wobi_valid"].to_numpy(dtype=bool)

    mid = df["mid_price"].to_numpy(dtype=np.float64)
    mid_v = df["mid_valid"].to_numpy(dtype=bool)

    spread = df["spread"].to_numpy(dtype=np.float64)
    spread_v = df["spread_valid"].to_numpy(dtype=bool)

    micro = df["microprice"].to_numpy(dtype=np.float64)
    micro_v = df["microprice_valid"].to_numpy(dtype=bool)

    mom = df["momentum"].to_numpy(dtype=np.float64)
    mom_v = df["momentum_valid"].to_numpy(dtype=bool)

    # 1. OBI & 2. WOBI
    feats[obi_v, 0] = obi[obi_v]
    mask[:, 0] = obi_v

    feats[wobi_v, 1] = wobi[wobi_v]
    mask[:, 1] = wobi_v

    # 3. Causal mid-price return in bps (requires valid t-1 and t)
    if n > 1:
        ret_v = mid_v[1:] & mid_v[:-1] & (mid[:-1] > 0.0)
        ret_vals = np.zeros(n - 1, dtype=np.float64)
        ret_vals[ret_v] = ((mid[1:][ret_v] - mid[:-1][ret_v]) / mid[:-1][ret_v]) * 10000.0
        feats[1:, 2] = np.where(ret_v, ret_vals, np.nan)
        mask[1:, 2] = ret_v

    # 4. Relative spread in bps
    sp_v = spread_v & mid_v & (mid > 0.0)
    feats[sp_v, 3] = (spread[sp_v] / mid[sp_v]) * 10000.0
    mask[:, 3] = sp_v

    # 5. Microprice bias in bps
    mp_v = micro_v & mid_v & (mid > 0.0)
    feats[mp_v, 4] = ((micro[mp_v] - mid[mp_v]) / mid[mp_v]) * 10000.0
    mask[:, 4] = mp_v

    # 6. Momentum in bps
    mo_v = mom_v & mid_v & (mid > 0.0)
    feats[mo_v, 5] = (mom[mo_v] / mid[mo_v]) * 10000.0
    mask[:, 5] = mo_v

    return feats, mask
