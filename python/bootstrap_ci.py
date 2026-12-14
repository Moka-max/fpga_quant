"""
Phase 4D Experiment 4: Paired Moving-Block Bootstrap Confidence Intervals.

Computes 95% CIs for (Adaptive SSM - Classical Linear SSM) on identical
evaluation observations while preserving temporal dependence via contiguous
overlapping blocks.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, mean_squared_error, r2_score


def _pair_metrics(
    y_true_ret: np.ndarray,
    y_true_lbl: np.ndarray,
    pred_ret_a: np.ndarray,
    pred_lbl_a: np.ndarray,
    pred_ret_c: np.ndarray,
    pred_lbl_c: np.ndarray,
) -> dict[str, float]:
    """Compute paired (Adaptive - Classical) differences on a given index slice."""
    nz = y_true_ret != 0.0
    if np.any(nz):
        da_a = float(np.mean(np.sign(pred_ret_a[nz]) == np.sign(y_true_ret[nz])))
        da_c = float(np.mean(np.sign(pred_ret_c[nz]) == np.sign(y_true_ret[nz])))
        d_da = da_a - da_c
    else:
        d_da = 0.0

    var_y = np.var(y_true_ret)
    r2_a = float(r2_score(y_true_ret, pred_ret_a)) if var_y > 0 else 0.0
    r2_c = float(r2_score(y_true_ret, pred_ret_c)) if var_y > 0 else 0.0
    d_r2 = r2_a - r2_c

    rmse_a = float(np.sqrt(mean_squared_error(y_true_ret, pred_ret_a)))
    rmse_c = float(np.sqrt(mean_squared_error(y_true_ret, pred_ret_c)))
    d_rmse = rmse_a - rmse_c

    f1_a = float(f1_score(y_true_lbl, pred_lbl_a, labels=[0, 1, 2], average="macro", zero_division=0))
    f1_c = float(f1_score(y_true_lbl, pred_lbl_c, labels=[0, 1, 2], average="macro", zero_division=0))
    d_f1 = f1_a - f1_c

    return {
        "delta_dir_acc": d_da,
        "delta_r2": d_r2,
        "delta_rmse": d_rmse,
        "delta_macro_f1": d_f1,
    }


def paired_moving_block_bootstrap(
    y_true_ret: np.ndarray,
    y_true_lbl: np.ndarray,
    pred_ret_a: np.ndarray,
    pred_lbl_a: np.ndarray,
    pred_ret_c: np.ndarray,
    pred_lbl_c: np.ndarray,
    block_length: int = 32,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    """
    Paired moving-block bootstrap preserving temporal dependence.
    If n <= block_length, falls back to block_length = max(1, n // 4).
    """
    n = len(y_true_ret)
    if n == 0:
        raise ValueError("Cannot bootstrap empty evaluation array.")
    if not (len(y_true_lbl) == len(pred_ret_a) == len(pred_lbl_a) == len(pred_ret_c) == len(pred_lbl_c) == n):
        raise ValueError("All paired prediction and target arrays must have identical length.")

    eff_block = min(block_length, max(1, n // 4)) if n <= block_length else block_length
    num_starts = n - eff_block + 1
    num_blocks = int(np.ceil(n / eff_block))

    observed = _pair_metrics(y_true_ret, y_true_lbl, pred_ret_a, pred_lbl_a, pred_ret_c, pred_lbl_c)

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in observed}

    for _ in range(n_bootstrap):
        starts = rng.integers(0, num_starts, size=num_blocks)
        idx = np.concatenate([np.arange(s, s + eff_block) for s in starts])[:n]
        m = _pair_metrics(
            y_true_ret[idx], y_true_lbl[idx],
            pred_ret_a[idx], pred_lbl_a[idx],
            pred_ret_c[idx], pred_lbl_c[idx],
        )
        for k, v in m.items():
            boot_vals[k].append(v)

    summary: dict[str, object] = {
        "n_obs": int(n),
        "block_length": int(eff_block),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
    for k, obs_v in observed.items():
        arr = np.asarray(boot_vals[k], dtype=np.float64)
        summary[k] = {
            "observed": float(obs_v),
            "boot_mean": float(np.mean(arr)),
            "boot_std": float(np.std(arr, ddof=1)),
            "ci95_low": float(np.quantile(arr, 0.025)),
            "ci95_high": float(np.quantile(arr, 0.975)),
        }
    return summary
