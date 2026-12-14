"""
Phase 4D Experiment 4: Multi-Session Expanding-Window Walk-Forward Evaluation.

Sessions:
  Development / Training History: 2026-11-23, 2026-11-25, 2026-11-26, 2026-11-27
  Sequential Evaluation Sessions: 2026-12-02, 2026-12-03 [SMALL SAMPLE], 2026-12-04, 2026-12-08

Compares Zero-Return, Ridge+BalLogReg, ClassicalLinearSSM(d=16), and
AdaptiveNeuralSSM(d=16) across seeds [42, 101, 202] with:
  - Contract identity & session boundary audit
  - Paired moving-block bootstrap CIs (Adaptive - Classical)
  - Adaptive transition stability diagnostics (0 < spectral_radius < 1)
  - Standardized single-thread CPU batch-size-1 latency benchmark
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
import torch
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from bootstrap_ci import paired_moving_block_bootstrap
from classical_ssm import ClassicalLinearSSM
from latency_benchmark import standardized_cpu_latency_bs1
from run_stationary_experiment import (
    compute_cls_metrics_v2,
    compute_reg_metrics_v2,
    get_train_device,
    set_deterministic,
    train_and_eval_torch_ssm,
)
from stability_diagnostics import analyze_adaptive_stability
from stationary_dataset import StationaryCrossSessionData, _build_split_sequences, _fit_scaler, _normalize
from stationary_features import STATIONARY_FEATURE_NAMES

SESSIONS = [
    ("2026-11-23", "fpga_features_nifty_20261123.parquet"),
    ("2026-11-25", "fpga_features_nifty_20261125.parquet"),
    ("2026-11-26", "fpga_features_nifty_20261126.parquet"),
    ("2026-11-27", "fpga_features_nifty_20261127.parquet"),
    ("2026-12-02", "fpga_features_nifty_20261202.parquet"),
    ("2026-12-03", "fpga_features_nifty_20261203.parquet"),
    ("2026-12-04", "fpga_features_nifty_20261204.parquet"),
    ("2026-12-08", "fpga_features_nifty_20261208.parquet"),
]

FOLDS = [
    {"fold": 1, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27"], "test_date": "2026-12-02"},
    {"fold": 2, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27", "2026-12-02"], "test_date": "2026-12-03"},
    {"fold": 3, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27", "2026-12-02", "2026-12-03"], "test_date": "2026-12-04"},
    {"fold": 4, "train_dates": ["2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27", "2026-12-02", "2026-12-03", "2026-12-04"], "test_date": "2026-12-08"},
]

SEEDS = [42, 101, 202]
SEQ_LEN = 32
STATE_DIM = 16
HORIZON = 5
NEUTRAL_THRESHOLD = 5e-6
BLOCK_LENGTH = 32
N_BOOTSTRAP = 500


def audit_sessions(sim_dir: Path) -> tuple[dict[str, dict], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Audit each session independently and build per-session causal sequences."""
    audit: dict[str, dict] = {}
    seq_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    prev_max_t = None

    for date_str, fname in SESSIONS:
        df = pd.read_parquet(sim_dir / fname)
        if not df["exchange_time_ns"].is_monotonic_increasing:
            raise AssertionError(f"{date_str}: exchange_time_ns not monotonic!")
        t_min, t_max = int(df["exchange_time_ns"].min()), int(df["exchange_time_ns"].max())
        if prev_max_t is not None and t_min <= prev_max_t:
            raise AssertionError(f"Session {date_str} overlaps chronologically with prior session!")
        prev_max_t = t_max

        symbols = sorted(df["symbol"].unique().tolist())
        x_raw, m, yr, yl = _build_split_sequences(df, SEQ_LEN, HORIZON, NEUTRAL_THRESHOLD)
        counts = np.bincount(yl, minlength=3).tolist()
        small_flag = len(df) < 2000

        audit[date_str] = {
            "file": fname,
            "rows": int(len(df)),
            "symbols": symbols,
            "t_min_ns": t_min,
            "t_max_ns": t_max,
            "sequences": int(len(yl)),
            "class_counts": {"DOWN": int(counts[0]), "NEUTRAL": int(counts[1]), "UP": int(counts[2])},
            "small_sample_flag": small_flag,
        }
        seq_cache[date_str] = (x_raw, m, yr, yl)

    return audit, seq_cache


def build_fold_dataset(
    train_dates: list[str],
    test_date: str,
    seq_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> StationaryCrossSessionData:
    """Assemble expanding-window fold without crossing any session boundary."""
    # Earlier sessions go to Train; final 15% of the latest train session (purged by H) goes to Val
    tr_x_list, tr_m_list, tr_yr_list, tr_yl_list = [], [], [], []
    for d in train_dates[:-1]:
        xr, m, yr, yl = seq_cache[d]
        tr_x_list.append(xr); tr_m_list.append(m); tr_yr_list.append(yr); tr_yl_list.append(yl)

    last_xr, last_m, last_yr, last_yl = seq_cache[train_dates[-1]]
    split_idx = int(0.85 * len(last_yl))
    va_start = min(len(last_yl) - 1, split_idx + HORIZON + SEQ_LEN)

    if split_idx > 0:
        tr_x_list.append(last_xr[:split_idx]); tr_m_list.append(last_m[:split_idx])
        tr_yr_list.append(last_yr[:split_idx]); tr_yl_list.append(last_yl[:split_idx])

    x_tr_raw = np.concatenate(tr_x_list, axis=0)
    m_tr = np.concatenate(tr_m_list, axis=0)
    y_tr_ret = np.concatenate(tr_yr_list, axis=0)
    y_tr_lbl = np.concatenate(tr_yl_list, axis=0)

    x_va_raw = last_xr[va_start:]
    m_va = last_m[va_start:]
    y_va_ret = last_yr[va_start:]
    y_va_lbl = last_yl[va_start:]

    x_te_raw, m_te, y_te_ret, y_te_lbl = seq_cache[test_date]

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
        metadata={
            "train_dates": train_dates,
            "test_date": test_date,
            "train_sequences": int(len(y_tr_lbl)),
            "val_sequences": int(len(y_va_lbl)),
            "test_sequences": int(len(y_te_lbl)),
        },
    )


def _predict_torch(model: torch.nn.Module, x: np.ndarray, m: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        pr_s, lg, _ = model(torch.from_numpy(x).float(), torch.from_numpy(m))
        return pr_s.numpy() / scale, torch.argmax(lg, dim=-1).numpy()


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sim_dir = project_root / "sim"
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    scale = float(cfg_a["target_scale"])
    mcfg = cfg_a["model"]

    audit, seq_cache = audit_sessions(sim_dir)
    print(f"Training device: {get_train_device()} | Audited 8 sessions. Contract rolls:", {d: a["symbols"] for d, a in audit.items()}, flush=True)

    wf_folds = []
    boot_per_session = {}
    stability_all = {}
    pooled_preds: dict[int, dict[str, list[np.ndarray]]] = {
        s: {"y_ret": [], "y_lbl": [], "pr_a": [], "pl_a": [], "pr_c": [], "pl_c": []} for s in SEEDS
    }
    pooled_full_preds: dict[int, dict[str, list[np.ndarray]]] = {
        s: {"y_ret": [], "y_lbl": [], "pr_a": [], "pl_a": [], "pr_c": [], "pl_c": []} for s in SEEDS
    }

    for fold_cfg in FOLDS:
        f_id = fold_cfg["fold"]
        t_dates = fold_cfg["train_dates"]
        te_date = fold_cfg["test_date"]
        ds = build_fold_dataset(t_dates, te_date, seq_cache)

        # Deterministic baselines
        zero_test = {
            "regression": compute_reg_metrics_v2(ds.y_test_ret, np.zeros_like(ds.y_test_ret)),
            "classification": compute_cls_metrics_v2(ds.y_test_lbl, np.ones_like(ds.y_test_lbl)),
        }

        def _last(x: np.ndarray, m: np.ndarray) -> np.ndarray:
            return np.concatenate([x[:, -1, :], m[:, -1, :].astype(np.float32)], axis=-1)

        tr_f, te_f = _last(ds.X_train, ds.M_train), _last(ds.X_test, ds.M_test)
        ridge = Ridge(alpha=1.0, random_state=42).fit(tr_f, ds.y_train_ret)
        logreg = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42).fit(tr_f, ds.y_train_lbl)
        lin_test = {
            "regression": compute_reg_metrics_v2(ds.y_test_ret, ridge.predict(te_f)),
            "classification": compute_cls_metrics_v2(ds.y_test_lbl, logreg.predict(te_f)),
        }

        seed_runs = []
        boot_per_session[te_date] = {}
        stability_all[te_date] = {}

        for seed in SEEDS:
            set_deterministic(seed)
            c_model = ClassicalLinearSSM(feature_dim=6, state_dim=STATE_DIM, num_classes=3, use_mask_channel=True)
            ckpt_c = sim_dir / "models_wf" / f"classical_f{f_id}_s{seed}.pt"
            res_c = train_and_eval_torch_ssm(c_model, ds, cfg_a, seed, ckpt_c)
            c_model.load_state_dict(torch.load(ckpt_c, map_location="cpu", weights_only=True))
            pr_c, pl_c = _predict_torch(c_model, ds.X_test, ds.M_test, scale)

            set_deterministic(seed)
            a_model = AdaptiveNeuralSSM(
                feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
                num_classes=3, dropout=float(mcfg["dropout"]),
                dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
                use_state_norm=bool(mcfg["use_state_norm"]),
            )
            ckpt_a = sim_dir / "models_wf" / f"adaptive_f{f_id}_s{seed}.pt"
            res_a = train_and_eval_torch_ssm(a_model, ds, cfg_a, seed, ckpt_a)
            a_model.load_state_dict(torch.load(ckpt_a, map_location="cpu", weights_only=True))
            pr_a, pl_a = _predict_torch(a_model, ds.X_test, ds.M_test, scale)

            stability_all[te_date][str(seed)] = analyze_adaptive_stability(a_model, ds.X_test, ds.M_test)
            boot_per_session[te_date][str(seed)] = paired_moving_block_bootstrap(
                ds.y_test_ret, ds.y_test_lbl, pr_a, pl_a, pr_c, pl_c,
                block_length=BLOCK_LENGTH, n_bootstrap=N_BOOTSTRAP, seed=seed,
            )

            pooled_preds[seed]["y_ret"].append(ds.y_test_ret)
            pooled_preds[seed]["y_lbl"].append(ds.y_test_lbl)
            pooled_preds[seed]["pr_a"].append(pr_a); pooled_preds[seed]["pl_a"].append(pl_a)
            pooled_preds[seed]["pr_c"].append(pr_c); pooled_preds[seed]["pl_c"].append(pl_c)

            if not audit[te_date]["small_sample_flag"]:
                pooled_full_preds[seed]["y_ret"].append(ds.y_test_ret)
                pooled_full_preds[seed]["y_lbl"].append(ds.y_test_lbl)
                pooled_full_preds[seed]["pr_a"].append(pr_a); pooled_full_preds[seed]["pl_a"].append(pl_a)
                pooled_full_preds[seed]["pr_c"].append(pr_c); pooled_full_preds[seed]["pl_c"].append(pl_c)

            seed_runs.append({
                "seed": seed,
                "classical_test": res_c["splits"]["test"],
                "adaptive_test": res_a["splits"]["test"],
            })
            cr, cc = res_c["splits"]["test"]["regression"], res_c["splits"]["test"]["classification"]
            ar, ac = res_a["splits"]["test"]["regression"], res_a["splits"]["test"]["classification"]
            print(
                f"[Fold {f_id} -> {te_date} | seed={seed}] "
                f"Classical Dir={cr['nonzero_dir_acc']:.4f} R2={cr['r2']:+.4f} F1={cc['macro_f1']:.4f} | "
                f"Adaptive Dir={ar['nonzero_dir_acc']:.4f} R2={ar['r2']:+.4f} F1={ac['macro_f1']:.4f}",
                flush=True,
            )

        wf_folds.append({
            "fold": f_id,
            "metadata": ds.metadata,
            "small_sample_flag": audit[te_date]["small_sample_flag"],
            "zero_test": zero_test,
            "linear_test": lin_test,
            "seed_runs": seed_runs,
        })

    # Pooled Bootstrap (All Dec vs Full-Size Dec excluding Dec 3)
    pooled_boot_all = {}
    pooled_boot_full = {}
    for seed in SEEDS:
        pa = pooled_preds[seed]
        pooled_boot_all[str(seed)] = paired_moving_block_bootstrap(
            np.concatenate(pa["y_ret"]), np.concatenate(pa["y_lbl"]),
            np.concatenate(pa["pr_a"]), np.concatenate(pa["pl_a"]),
            np.concatenate(pa["pr_c"]), np.concatenate(pa["pl_c"]),
            block_length=BLOCK_LENGTH, n_bootstrap=N_BOOTSTRAP, seed=seed,
        )
        pf = pooled_full_preds[seed]
        pooled_boot_full[str(seed)] = paired_moving_block_bootstrap(
            np.concatenate(pf["y_ret"]), np.concatenate(pf["y_lbl"]),
            np.concatenate(pf["pr_a"]), np.concatenate(pf["pl_a"]),
            np.concatenate(pf["pr_c"]), np.concatenate(pf["pl_c"]),
            block_length=BLOCK_LENGTH, n_bootstrap=N_BOOTSTRAP, seed=seed,
        )

    # Standardized CPU Batch-Size-1 Latency Benchmark
    c_bench = ClassicalLinearSSM(feature_dim=6, state_dim=STATE_DIM, num_classes=3, use_mask_channel=True)
    a_bench = AdaptiveNeuralSSM(
        feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
        num_classes=3, dropout=float(mcfg["dropout"]),
        dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
        use_state_norm=bool(mcfg["use_state_norm"]),
    )
    latency_res = {
        "classical_ssm_bs1": standardized_cpu_latency_bs1(c_bench, seq_len=SEQ_LEN, warmup_iters=50, timed_iters=500),
        "adaptive_ssm_bs1": standardized_cpu_latency_bs1(a_bench, seq_len=SEQ_LEN, warmup_iters=50, timed_iters=500),
    }

    (sim_dir / "phase4d_walk_forward_results.json").write_text(
        json.dumps({"audit": audit, "folds": wf_folds}, indent=2), encoding="utf-8"
    )
    (sim_dir / "phase4d_bootstrap_results.json").write_text(
        json.dumps({"per_session": boot_per_session, "pooled_all_dec": pooled_boot_all, "pooled_excl_dec03": pooled_boot_full}, indent=2),
        encoding="utf-8",
    )
    (sim_dir / "phase4d_stability_diagnostics.json").write_text(
        json.dumps(stability_all, indent=2), encoding="utf-8"
    )
    (sim_dir / "phase4d_latency_results.json").write_text(
        json.dumps(latency_res, indent=2), encoding="utf-8"
    )
    print("Saved all 4 walk-forward JSON outputs to", sim_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
