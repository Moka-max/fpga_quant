"""
Phase 4D: Cross-Session Generalization Experiment Runner.

Compares Zero-Return, Ridge+LogReg, ClassicalLinearSSM, and AdaptiveNeuralSSM
on identical features, targets (H=5, neutral=5e-6), and splits:
  - Train & Validation: Session 1 (2026-11-26)
  - Cross-Session Test: Session 2 (2026-11-27)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from classical_ssm import ClassicalLinearSSM
from evaluate_adaptive_ssm import benchmark_inference, measure_model_footprint
from evaluate_classical_ssm import (
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_linear_baseline,
    evaluate_zero_baseline,
)
from session_dataset_loader import CrossSessionData, load_cross_session_data
from train_adaptive_ssm import train_single_adaptive_ssm
from train_classical_ssm import train_single_ssm


def _time_linear_inference(X: np.ndarray, M: np.ndarray) -> dict[str, float]:
    # Lightweight timing for Ridge/Linear baseline reference
    t0 = time.perf_counter()
    _ = np.concatenate([X[:, -1, :], M[:, -1, :].astype(np.float32)], axis=-1)
    dt = time.perf_counter() - t0
    return {"batch_latency_ms": dt * 1000.0, "num_samples": len(X)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4D cross-session experiment (2026-11-26 -> 2026-11-27).")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    s1_path = project_root / "sim" / "fpga_features_nifty_20261126.parquet"
    s2_path = project_root / "sim" / "fpga_features_nifty_20261127.parquet"

    cs: CrossSessionData = load_cross_session_data(
        session1_parquet=s1_path,
        session2_parquet=s2_path,
        seq_len=args.seq_len,
        horizon_steps=5,
        neutral_threshold=5e-6,
    )
    print("Loaded cross-session splits:", cs.metadata)

    data_dict = {
        "X_train": cs.X_train, "X_train_mask": cs.M_train, "y_train_ret": cs.y_train_ret, "y_train_lbl": cs.y_train_lbl,
        "X_val": cs.X_val, "X_val_mask": cs.M_val, "y_val_ret": cs.y_val_ret, "y_val_lbl": cs.y_val_lbl,
        "X_test": cs.X_test, "X_test_mask": cs.M_test, "y_test_ret": cs.y_test_ret, "y_test_lbl": cs.y_test_lbl,
    }

    # 1. Zero-Return & Linear Baselines
    zero_res = {
        "train": evaluate_zero_baseline(cs.y_train_ret, cs.y_train_lbl),
        "val": evaluate_zero_baseline(cs.y_val_ret, cs.y_val_lbl),
        "test": evaluate_zero_baseline(cs.y_test_ret, cs.y_test_lbl),
    }
    lin_res = evaluate_linear_baseline(
        cs.X_train, cs.M_train, cs.y_train_ret, cs.y_train_lbl,
        cs.X_val, cs.M_val, cs.y_val_ret, cs.y_val_lbl,
        cs.X_test, cs.M_test, cs.y_test_ret, cs.y_test_lbl,
        seed=args.seed,
    )

    # 2. Classical Linear SSM
    cfg_c = yaml.safe_load((project_root / "python" / "ssm_experiment_config.yaml").read_text(encoding="utf-8"))
    cfg_c["seed"] = args.seed
    ckpt_c = project_root / "sim" / "models_cross" / f"classical_ssm_L{args.seq_len}_d{args.state_dim}.pt"
    res_c = train_single_ssm(data_dict, state_dim=args.state_dim, cfg=cfg_c, ckpt_path=ckpt_c)

    # Measure Classical SSM inference latency
    c_model = ClassicalLinearSSM(feature_dim=6, state_dim=args.state_dim, num_classes=3, use_mask_channel=True)
    c_model.load_state_dict(torch.load(ckpt_c, weights_only=True))
    res_c["footprint"] = measure_model_footprint(c_model)
    res_c["inference_test"] = benchmark_inference(c_model, cs.X_test, cs.M_test)

    # 3. Adaptive Neural SSM
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    ckpt_a = project_root / "sim" / "models_cross" / f"adaptive_ssm_L{args.seq_len}_d{args.state_dim}_s{args.seed}.pt"
    pred_a = project_root / "sim" / "predictions_cross" / f"adaptive_preds_L{args.seq_len}_d{args.state_dim}_s{args.seed}.npz"
    res_a = train_single_adaptive_ssm(data_dict, args.seq_len, args.state_dim, args.seed, cfg_a, ckpt_a, pred_a)

    # Print comparison summary
    print("\n=== CROSS-SESSION TEST (2026-11-27) COMPARISON ===")
    for name, sp_res in [
        ("Zero-Return", zero_res["test"]),
        ("Ridge+LogReg", lin_res["test"]),
        (f"ClassicalSSM(d={args.state_dim})", res_c["splits"]["test"]),
        (f"AdaptiveSSM(d={args.state_dim})", res_a["splits"]["test"]),
    ]:
        rg = sp_res["regression"]
        cl = sp_res["classification"]
        print(
            f"{name:22s} | DirAcc={rg['dir_acc']:.4f} R2={rg['r2']:.4f} "
            f"MAE={rg['mae']:.3e} RMSE={rg['rmse']:.3e} | F1={cl['f1_macro']:.4f} CM={cl['confusion_matrix']}"
        )

    out_json = project_root / "sim" / "phase4d_cross_session_results.json"
    out_json.write_text(
        json.dumps(
            {
                "metadata": cs.metadata,
                "zero_baseline": zero_res,
                "linear_baseline": lin_res,
                "classical_ssm": res_c,
                "adaptive_ssm": res_a,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Saved cross-session results ->", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
