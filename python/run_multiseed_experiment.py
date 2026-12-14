"""
Phase 4D Experiment 3: Multi-Seed Robustness & Adaptive Dynamics Evaluation.

Runs Ridge+BalLogReg, ClassicalLinearSSM, and AdaptiveNeuralSSM across
seeds [42, 101, 202] on the identical stationary cross-session dataset
(L=32, d=16, H=5, neutral=5e-6, 2026-11-26 Train/Val -> 2026-11-27 Test).
Also inspects AdaptiveNeuralSSM internal transition dynamics (A_t, dt_t, ||h_t||).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
import torch
import torch.nn.functional as F
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from classical_ssm import ClassicalLinearSSM
from run_stationary_experiment import (
    compute_cls_metrics_v2,
    compute_reg_metrics_v2,
    set_deterministic,
    train_and_eval_torch_ssm,
)
from stationary_dataset import StationaryCrossSessionData, load_stationary_cross_session

SEEDS = [42, 101, 202]
SEQ_LEN = 32
STATE_DIM = 16


def inspect_adaptive_dynamics(
    model: AdaptiveNeuralSSM,
    X_test: np.ndarray,
    M_test: np.ndarray,
) -> dict[str, object]:
    """Trace internal A_t, dt_t, and ||h_t||_2 on Test without modifying adaptive_ssm.py."""
    model.eval()
    tx = torch.from_numpy(X_test).float()
    tm = torch.from_numpy(M_test).float()

    with torch.no_grad():
        u = torch.cat([tx * tm, tm], dim=-1)
        z = model.input_proj(u)
        neg_lambda = -torch.exp(model.A_log).view(1, model.state_dim)
        dt_all = torch.clamp(F.softplus(model.dt_proj(z)), min=model.dt_min, max=model.dt_max)
        b_all = model.B_proj(z)
        v_all = torch.tanh(model.v_proj(z))
        step_valid = (tm.sum(dim=-1, keepdim=True) > 0).float()

        h = torch.zeros(len(tx), model.state_dim)
        a_hist = []
        dt_hist = []
        h_norms = []
        for t in range(tx.shape[1]):
            vt = step_valid[:, t, :]
            dt_t = dt_all[:, t, :] * vt
            a_t = torch.exp(dt_t * neg_lambda)
            h_next = a_t * h + dt_t * (b_all[:, t, :] * v_all[:, t, :])
            h = torch.where(vt > 0, model.state_norm(h_next), h)
            a_hist.append(a_t.mean(dim=-1).numpy())      # (N,)
            dt_hist.append(dt_t.mean(dim=-1).numpy())    # (N,)
            h_norms.append(torch.norm(h, dim=-1).numpy()) # (N,)

    a_arr = np.stack(a_hist, axis=1)      # (N, L)
    dt_arr = np.stack(dt_hist, axis=1)    # (N, L)
    hn_arr = np.stack(h_norms, axis=1)    # (N, L)

    # Per-sequence mean A_t, dt_t and last-step |OBI|, |WOBI|, spread_bps, seq return volatility
    a_seq_mean = a_arr.mean(axis=1)
    dt_seq_mean = dt_arr.mean(axis=1)
    a_within_std = float(np.mean(np.std(a_arr, axis=1)))
    dt_within_std = float(np.mean(np.std(dt_arr, axis=1)))

    abs_obi = np.abs(X_test[:, -1, 0])
    abs_wobi = np.abs(X_test[:, -1, 1])
    seq_vol = np.std(X_test[:, :, 2], axis=1)

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    return {
        "state_norm_stats": {
            "mean": float(np.mean(hn_arr)),
            "std": float(np.std(hn_arr)),
            "min": float(np.min(hn_arr)),
            "max": float(np.max(hn_arr)),
            "p95": float(np.quantile(hn_arr, 0.95)),
        },
        "A_t_stats": {
            "mean": float(np.mean(a_arr)),
            "std": float(np.std(a_arr)),
            "min": float(np.min(a_arr)),
            "max": float(np.max(a_arr)),
            "within_seq_std_mean": a_within_std,
        },
        "dt_t_stats": {
            "mean": float(np.mean(dt_arr)),
            "std": float(np.std(dt_arr)),
            "min": float(np.min(dt_arr)),
            "max": float(np.max(dt_arr)),
            "within_seq_std_mean": dt_within_std,
        },
        "correlations_with_A_t": {
            "abs_obi": _corr(a_seq_mean, abs_obi),
            "abs_wobi": _corr(a_seq_mean, abs_wobi),
            "seq_mid_ret_vol": _corr(a_seq_mean, seq_vol),
        },
        "correlations_with_dt_t": {
            "abs_obi": _corr(dt_seq_mean, abs_obi),
            "abs_wobi": _corr(dt_seq_mean, abs_wobi),
            "seq_mid_ret_vol": _corr(dt_seq_mean, seq_vol),
        },
    }


def _save_preds(model: torch.nn.Module, ds: StationaryCrossSessionData, scale: float, out_path: Path) -> None:
    model.eval()
    with torch.no_grad():
        pr_s, lg, _ = model(torch.from_numpy(ds.X_test).float(), torch.from_numpy(ds.M_test))
        pr = pr_s.numpy() / scale
        pl = torch.argmax(lg, dim=-1).numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, y_test_ret=ds.y_test_ret, y_test_lbl=ds.y_test_lbl, pred_ret=pr, pred_lbl=pl)


def _agg_metrics(runs: list[dict[str, object]]) -> dict[str, object]:
    def _ms(vals: list[float]) -> dict[str, float]:
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    test_regs = [r["splits"]["test"]["regression"] for r in runs]
    test_clss = [r["splits"]["test"]["classification"] for r in runs]
    lats = [r["inference_test"]["per_sample_latency_us"] for r in runs]

    return {
        "nonzero_dir_acc": _ms([x["nonzero_dir_acc"] for x in test_regs]),
        "r2": _ms([x["r2"] for x in test_regs]),
        "mae": _ms([x["mae"] for x in test_regs]),
        "rmse": _ms([x["rmse"] for x in test_regs]),
        "mean_prediction_bias": _ms([x["mean_prediction_bias"] for x in test_regs]),
        "macro_f1": _ms([x["macro_f1"] for x in test_clss]),
        "accuracy": _ms([x["accuracy"] for x in test_clss]),
        "precision_per_class_mean": [float(np.mean([x["per_class_precision"][c] for x in test_clss])) for c in range(3)],
        "recall_per_class_mean": [float(np.mean([x["per_class_recall"][c] for x in test_clss])) for c in range(3)],
        "per_sample_latency_us": _ms(lats),
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    s1 = project_root / "sim" / "fpga_features_nifty_20261126.parquet"
    s2 = project_root / "sim" / "fpga_features_nifty_20261127.parquet"
    ds = load_stationary_cross_session(s1, s2, seq_len=SEQ_LEN, horizon_steps=5, neutral_threshold=5e-6)

    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    scale = float(cfg_a["target_scale"])
    mcfg = cfg_a["model"]

    def _last(x: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.concatenate([x[:, -1, :], m[:, -1, :].astype(np.float32)], axis=-1)

    tr_f, va_f, te_f = _last(ds.X_train, ds.M_train), _last(ds.X_val, ds.M_val), _last(ds.X_test, ds.M_test)

    ridge_runs, classical_runs, adaptive_runs = [], [], []
    paired_diffs = []
    dynamics_by_seed = {}

    for seed in SEEDS:
        # 1. Ridge + BalLogReg
        t0 = time.perf_counter()
        ridge = Ridge(alpha=1.0, random_state=seed).fit(tr_f, ds.y_train_ret)
        logreg = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed).fit(tr_f, ds.y_train_lbl)
        t_inf = time.perf_counter()
        pr_lin = ridge.predict(te_f)
        pl_lin = logreg.predict(te_f)
        lat_us = ((time.perf_counter() - t_inf) / len(te_f)) * 1e6
        pred_dir = project_root / "sim" / "predictions_multiseed"
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_dir / f"linear_s{seed}.npz",
            y_test_ret=ds.y_test_ret, y_test_lbl=ds.y_test_lbl, pred_ret=pr_lin, pred_lbl=pl_lin,
        )
        ridge_runs.append({
            "seed": seed,
            "inference_test": {"per_sample_latency_us": lat_us},
            "splits": {
                "test": {
                    "regression": compute_reg_metrics_v2(ds.y_test_ret, pr_lin),
                    "classification": compute_cls_metrics_v2(ds.y_test_lbl, pl_lin),
                }
            },
        })

        # 2. Classical Linear SSM
        set_deterministic(seed)
        c_model = ClassicalLinearSSM(feature_dim=6, state_dim=STATE_DIM, num_classes=3, use_mask_channel=True)
        ckpt_c = project_root / "sim" / "models_multiseed" / f"classical_s{seed}.pt"
        res_c = train_and_eval_torch_ssm(c_model, ds, cfg_a, seed, ckpt_c)
        c_model.load_state_dict(torch.load(ckpt_c, weights_only=True))
        _save_preds(c_model, ds, scale, project_root / "sim" / "predictions_multiseed" / f"classical_s{seed}.npz")
        res_c["seed"] = seed
        classical_runs.append(res_c)

        # 3. Adaptive Neural SSM
        set_deterministic(seed)
        a_model = AdaptiveNeuralSSM(
            feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
            num_classes=3, dropout=float(mcfg["dropout"]),
            dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
            use_state_norm=bool(mcfg["use_state_norm"]),
        )
        ckpt_a = project_root / "sim" / "models_multiseed" / f"adaptive_s{seed}.pt"
        res_a = train_and_eval_torch_ssm(a_model, ds, cfg_a, seed, ckpt_a)
        a_model.load_state_dict(torch.load(ckpt_a, weights_only=True))
        _save_preds(a_model, ds, scale, project_root / "sim" / "predictions_multiseed" / f"adaptive_s{seed}.npz")
        res_a["seed"] = seed
        adaptive_runs.append(res_a)
        dynamics_by_seed[str(seed)] = inspect_adaptive_dynamics(a_model, ds.X_test, ds.M_test)

        # Paired difference (Adaptive - Classical) on Test
        cr, cc = res_c["splits"]["test"]["regression"], res_c["splits"]["test"]["classification"]
        ar, ac = res_a["splits"]["test"]["regression"], res_a["splits"]["test"]["classification"]
        paired_diffs.append({
            "seed": seed,
            "delta_dir_acc": float(ar["nonzero_dir_acc"] - cr["nonzero_dir_acc"]),
            "delta_r2": float(ar["r2"] - cr["r2"]),
            "delta_rmse": float(ar["rmse"] - cr["rmse"]),
            "delta_macro_f1": float(ac["macro_f1"] - cc["macro_f1"]),
        })
        print(
            f"[seed={seed}] Classical: Dir={cr['nonzero_dir_acc']:.4f} R2={cr['r2']:+.4f} F1={cc['macro_f1']:.4f} | "
            f"Adaptive: Dir={ar['nonzero_dir_acc']:.4f} R2={ar['r2']:+.4f} F1={ac['macro_f1']:.4f}"
        )

    out = {
        "metadata": ds.metadata,
        "seeds": SEEDS,
        "summary": {
            "linear": _agg_metrics(ridge_runs),
            "classical_ssm": _agg_metrics(classical_runs),
            "adaptive_ssm": _agg_metrics(adaptive_runs),
        },
        "paired_differences_adaptive_minus_classical": paired_diffs,
        "adaptive_dynamics": dynamics_by_seed,
        "runs": {
            "linear": ridge_runs,
            "classical_ssm": classical_runs,
            "adaptive_ssm": adaptive_runs,
        },
    }

    out_path = project_root / "sim" / "phase4d_multiseed_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved multi-seed results ->", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
