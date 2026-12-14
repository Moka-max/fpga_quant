"""
Phase 4F: Systematic Holding Horizon Optimization (H in [5, 15, 30, 60, 90, 120, 180]).

Freezes ClassicalLinearSSM(d=16) and AdaptiveNeuralSSM(d=16) architectures,
enforces horizon-aware purge gaps (H + L) around validation boundaries,
and evaluates Ridge, Classical SSM, and Adaptive SSM across:
  - Horizons: 5, 15, 30, 60, 90, 120, 180
  - Thresholds: 0.25, 0.5, 0.75, 1.0 bps
  - Transaction costs: 0.0 (Gross), 2.19 (Prop F&O), 5.672 (Nov 2026 STT), 10.0 (Stress) bps
  - Seeds: [42, 101, 202]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from classical_ssm import ClassicalLinearSSM
from run_phase4e_backtest import simulate_non_overlapping_trades
from run_stationary_experiment import set_deterministic, train_and_eval_torch_ssm
from stationary_dataset import StationaryCrossSessionData, _build_split_sequences, _fit_scaler, _normalize
from walk_forward_multiday import SEEDS, SEQ_LEN, SESSIONS, STATE_DIM, _predict_torch

HORIZONS = [5, 15, 30, 60, 90, 120, 180]
THRESHOLDS_BPS = [0.25, 0.5, 0.75, 1.0]
COSTS_BPS = {
    "gross_0bps": 0.0,
    "prop_fo_2.19bps": 2.19,
    "stt_nov2026_5.67bps": 5.672,
    "stress_10bps": 10.0,
}

# Expanding-window folds targeting the 3 full-size December sessions
EVAL_FOLDS = [
    {"fold": 1, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27"], "test_date": "2026-12-02"},
    {"fold": 3, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27", "2026-12-02", "2026-12-03"], "test_date": "2026-12-04"},
    {"fold": 4, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27", "2026-12-02", "2026-12-03", "2026-12-04"], "test_date": "2026-12-08"},
]


def build_horizon_fold(
    raw_dfs: dict[str, pd.DataFrame],
    train_dates: list[str],
    test_date: str,
    horizon: int,
    neutral_threshold: float = 5e-6,
) -> StationaryCrossSessionData:
    """Build fold with horizon-aware purge gap (horizon + SEQ_LEN) around Val split."""
    tr_x_l, tr_m_l, tr_yr_l, tr_yl_l = [], [], [], []
    for d in train_dates[:-1]:
        xr, m, yr, yl = _build_split_sequences(raw_dfs[d], SEQ_LEN, horizon, neutral_threshold)
        tr_x_l.append(xr); tr_m_l.append(m); tr_yr_l.append(yr); tr_yl_l.append(yl)

    last_xr, last_m, last_yr, last_yl = _build_split_sequences(raw_dfs[train_dates[-1]], SEQ_LEN, horizon, neutral_threshold)
    purge = horizon + SEQ_LEN
    split_idx = int(0.85 * len(last_yl))
    va_start = min(len(last_yl) - 1, split_idx + purge)

    if split_idx > 0:
        tr_x_l.append(last_xr[:split_idx]); tr_m_l.append(last_m[:split_idx])
        tr_yr_l.append(last_yr[:split_idx]); tr_yl_l.append(last_yl[:split_idx])

    x_tr_raw = np.concatenate(tr_x_l, axis=0)
    m_tr = np.concatenate(tr_m_l, axis=0)
    y_tr_ret = np.concatenate(tr_yr_l, axis=0)
    y_tr_lbl = np.concatenate(tr_yl_l, axis=0)

    x_va_raw = last_xr[va_start:]
    m_va = last_m[va_start:]
    y_va_ret = last_yr[va_start:]
    y_va_lbl = last_yl[va_start:]

    x_te_raw, m_te, y_te_ret, y_te_lbl = _build_split_sequences(raw_dfs[test_date], SEQ_LEN, horizon, neutral_threshold)

    means, stds = _fit_scaler(x_tr_raw, m_tr)
    x_tr = _normalize(x_tr_raw, m_tr, means, stds)
    x_va = _normalize(x_va_raw, m_va, means, stds)
    x_te = _normalize(x_te_raw, m_te, means, stds)

    counts = np.bincount(y_tr_lbl, minlength=3).astype(np.float64)
    class_weights = (len(y_tr_lbl) / (3.0 * np.maximum(counts, 1.0))).astype(np.float32)

    return StationaryCrossSessionData(
        X_train=x_tr, M_train=m_tr, y_train_ret=y_tr_ret, y_train_lbl=y_tr_lbl,
        X_val=x_va, M_val=m_va, y_val_ret=y_va_ret, y_val_lbl=y_va_lbl,
        X_test=x_te, M_test=m_te, y_test_ret=y_te_ret, y_test_lbl=y_te_lbl,
        scaler_mean=means, scaler_std=stds, class_weights=class_weights,
        metadata={"horizon": horizon, "purge": purge, "test_date": test_date},
    )


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sim_dir = project_root / "sim"
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    scale = float(cfg_a["target_scale"])
    mcfg = cfg_a["model"]

    raw_dfs = {d: pd.read_parquet(sim_dir / fname) for d, fname in SESSIONS}
    all_results: dict[str, object] = {"horizons": HORIZONS, "results": {}}

    for h in HORIZONS:
        print(f"\n================ HORIZON H={h} ================", flush=True)
        pooled_y: list[np.ndarray] = []
        pooled_ridge: list[np.ndarray] = []
        pooled_c: dict[int, list[np.ndarray]] = {s: [] for s in SEEDS}
        pooled_a: dict[int, list[np.ndarray]] = {s: [] for s in SEEDS}

        for fcfg in EVAL_FOLDS:
            f_id = fcfg["fold"]
            te_date = fcfg["test_date"]
            ds = build_horizon_fold(raw_dfs, fcfg["train_dates"], te_date, horizon=h)
            pooled_y.append(ds.y_test_ret)

            tr_f = np.concatenate([ds.X_train[:, -1, :], ds.M_train[:, -1, :].astype(np.float32)], axis=-1)
            te_f = np.concatenate([ds.X_test[:, -1, :], ds.M_test[:, -1, :].astype(np.float32)], axis=-1)
            ridge = Ridge(alpha=1.0, random_state=42).fit(tr_f, ds.y_train_ret)
            pooled_ridge.append(ridge.predict(te_f))

            for seed in SEEDS:
                set_deterministic(seed)
                c_model = ClassicalLinearSSM(feature_dim=6, state_dim=STATE_DIM, num_classes=3, use_mask_channel=True)
                ckpt_c = sim_dir / "models_phase4f" / f"classical_H{h}_f{f_id}_s{seed}.pt"
                train_and_eval_torch_ssm(c_model, ds, cfg_a, seed, ckpt_c)
                c_model.load_state_dict(torch.load(ckpt_c, map_location="cpu", weights_only=True))
                pr_c, _ = _predict_torch(c_model, ds.X_test, ds.M_test, scale)
                pooled_c[seed].append(pr_c)

                set_deterministic(seed)
                a_model = AdaptiveNeuralSSM(
                    feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
                    num_classes=3, dropout=float(mcfg["dropout"]),
                    dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
                    use_state_norm=bool(mcfg["use_state_norm"]),
                )
                ckpt_a = sim_dir / "models_phase4f" / f"adaptive_H{h}_f{f_id}_s{seed}.pt"
                train_and_eval_torch_ssm(a_model, ds, cfg_a, seed, ckpt_a)
                a_model.load_state_dict(torch.load(ckpt_a, map_location="cpu", weights_only=True))
                pr_a, _ = _predict_torch(a_model, ds.X_test, ds.M_test, scale)
                pooled_a[seed].append(pr_a)

        y_all = np.concatenate(pooled_y)
        pr_r_all = np.concatenate(pooled_ridge)
        pr_c_ens = np.mean([np.concatenate(pooled_c[s]) for s in SEEDS], axis=0)
        pr_a_ens = np.mean([np.concatenate(pooled_a[s]) for s in SEEDS], axis=0)

        ic_r = float(np.corrcoef(y_all, pr_r_all)[0, 1])
        ic_c = float(np.corrcoef(y_all, pr_c_ens)[0, 1])
        ic_a = float(np.corrcoef(y_all, pr_a_ens)[0, 1])
        print(f"[H={h}] OOS IC: Ridge={ic_r:+.4f} | Classical={ic_c:+.4f} | Adaptive={ic_a:+.4f}", flush=True)

        h_grid = {}
        for tau in THRESHOLDS_BPS:
            h_grid[f"tau_{tau}bps"] = {}
            for cname, cbps in COSTS_BPS.items():
                h_grid[f"tau_{tau}bps"][cname] = {
                    "ridge": simulate_non_overlapping_trades(y_all, pr_r_all, tau, cbps, horizon=h),
                    "classical": simulate_non_overlapping_trades(y_all, pr_c_ens, tau, cbps, horizon=h),
                    "adaptive": simulate_non_overlapping_trades(y_all, pr_a_ens, tau, cbps, horizon=h),
                }
        all_results["results"][f"H{h}"] = {"n_obs": int(len(y_all)), "oos_ic": {"ridge": ic_r, "classical": ic_c, "adaptive": ic_a}, "grid": h_grid}

    out_path = sim_dir / "phase4f_horizon_sweep_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("Saved Phase 4F results ->", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
