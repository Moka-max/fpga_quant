"""
Phase 4B: Configurable Prediction Target Generator.

Computes future mid-price return:
    r_{t,H} = (P_{t+H} - P_t) / P_t
only when both P_t and P_{t+H} are valid mid-price observations (mid_valid == True).
Assigns 3-class labels:
    0 = DOWN    (r_{t,H} < -neutral_threshold)
    1 = NEUTRAL (|r_{t,H}| <= neutral_threshold)
    2 = UP      (r_{t,H} >  neutral_threshold)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASS_NAMES = {0: "DOWN", 1: "NEUTRAL", 2: "UP"}


def generate_targets(
    df: pd.DataFrame,
    horizon_steps: int = 5,
    neutral_threshold: float = 1e-4,  # 1.0 bps = 0.0001
) -> pd.DataFrame:
    """Add `target_return`, `target_label`, and `target_valid` columns without mutating input."""
    if horizon_steps < 1:
        raise ValueError("horizon_steps must be >= 1.")
    if neutral_threshold < 0.0:
        raise ValueError("neutral_threshold must be >= 0.0.")

    out = df.copy()
    mid = out["mid_price"].to_numpy(dtype=np.float64)
    mid_valid = out["mid_valid"].to_numpy(dtype=bool)
    n = len(out)

    target_ret = np.full(n, np.nan, dtype=np.float64)
    target_label = np.full(n, -1, dtype=np.int64)
    target_valid = np.zeros(n, dtype=bool)

    for t in range(n - horizon_steps):
        if mid_valid[t] and mid_valid[t + horizon_steps] and mid[t] > 0.0:
            r = (mid[t + horizon_steps] - mid[t]) / mid[t]
            target_ret[t] = r
            target_valid[t] = True
            if r > neutral_threshold:
                target_label[t] = 2  # UP
            elif r < -neutral_threshold:
                target_label[t] = 0  # DOWN
            else:
                target_label[t] = 1  # NEUTRAL

    out["target_return"] = target_ret
    out["target_label"] = target_label
    out["target_valid"] = target_valid
    return out
