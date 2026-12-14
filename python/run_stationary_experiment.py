"""
Phase 4D Experiment 2: Stationary Features + Balanced Classification Runner.

Compares Zero-Return, Ridge + Balanced LogReg, ClassicalLinearSSM (weighted CE),
and AdaptiveNeuralSSM (weighted CE) on identical stationary bps features
(L=32, d=16, seed=42) across 2026-11-26 (Train/Val) -> 2026-11-27 (Test).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from classical_ssm import ClassicalLinearSSM
from evaluate_adaptive_ssm import benchmark_inference, measure_model_footprint
from stationary_dataset import StationaryCrossSessionData, load_stationary_cross_session


def set_deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_train_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_reg_metrics_v2(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else 0.0
    bias = float(np.mean(y_pred - y_true))

    nz_true = y_true != 0.0
    dir_acc = float(np.mean(np.sign(y_pred[nz_true]) == np.sign(y_true[nz_true]))) if np.any(nz_true) else 0.0

    nz_pred = y_pred != 0.0
    coverage = float(np.mean(nz_pred))
    both_nz = nz_true & nz_pred
    nonzero_dir_acc = float(np.mean(np.sign(y_pred[both_nz]) == np.sign(y_true[both_nz]))) if np.any(both_nz) else None

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mean_prediction_bias": bias,
        "dir_acc": dir_acc,
        "nonzero_dir_acc": nonzero_dir_acc,
        "directional_coverage": coverage,
    }


def compute_cls_metrics_v2(y_true_lbl: np.ndarray, y_pred_lbl: np.ndarray) -> dict[str, object]:
    cm = confusion_matrix(y_true_lbl, y_pred_lbl, labels=[0, 1, 2])
    p_per = precision_score(y_true_lbl, y_pred_lbl, labels=[0, 1, 2], average=None, zero_division=0)
    r_per = recall_score(y_true_lbl, y_pred_lbl, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true_lbl, y_pred_lbl)),
        "macro_f1": float(f1_score(y_true_lbl, y_pred_lbl, labels=[0, 1, 2], average="macro", zero_division=0)),
        "per_class_precision": [float(x) for x in p_per],
        "per_class_recall": [float(x) for x in r_per],
        "actual_class_counts": [int(x) for x in cm.sum(axis=1)],
        "pred_class_counts": [int(x) for x in cm.sum(axis=0)],
        "confusion_matrix": cm.tolist(),
    }


def train_and_eval_torch_ssm(
    model: nn.Module,
    ds: StationaryCrossSessionData,
    cfg: dict,
    seed: int,
    ckpt_path: Path,
) -> dict[str, object]:
    tcfg = cfg["training"]
    scale = float(cfg["target_scale"])
    set_deterministic(seed)
    device = get_train_device()
    model = model.to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(ds.X_train).float(),
        torch.from_numpy(ds.M_train),
        torch.from_numpy(ds.y_train_ret * scale).float(),
        torch.from_numpy(ds.y_train_lbl).long(),
    )
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, generator=gen)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    mse_fn = nn.MSELoss()
    ce_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(ds.class_weights).float().to(device))
    cls_w = float(tcfg["cls_loss_weight"])
    grad_clip = float(tcfg["grad_clip"])

    tx_va = torch.from_numpy(ds.X_val).float().to(device)
    tm_va = torch.from_numpy(ds.M_val).to(device)
    ty_va_r = torch.from_numpy(ds.y_val_ret * scale).float().to(device)
    ty_va_l = torch.from_numpy(ds.y_val_lbl).long().to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    patience = int(tcfg["patience"])
    history: list[dict[str, float]] = []

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for bx, bm, by_r, by_l in tr_loader:
            bx, bm = bx.to(device), bm.to(device)
            by_r, by_l = by_r.to(device), by_l.to(device)
            opt.zero_grad()
            pr, logits, _ = model(bx, bm)
            loss = mse_fn(pr, by_r) + cls_w * ce_fn(logits, by_l)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tr_sum += float(loss.item()) * len(bx)
            tr_n += len(bx)

        model.eval()
        with torch.no_grad():
            va_pr, va_lg, _ = model(tx_va, tm_va)
            va_loss = float((mse_fn(va_pr, ty_va_r) + cls_w * ce_fn(va_lg, ty_va_l)).item())

        history.append({"epoch": epoch, "train_loss": tr_sum / max(1, tr_n), "val_loss": va_loss})
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            no_improve = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    splits_out: dict[str, object] = {}
    for sp, x_arr, m_arr, yr, yl in [
        ("train", ds.X_train, ds.M_train, ds.y_train_ret, ds.y_train_lbl),
        ("val", ds.X_val, ds.M_val, ds.y_val_ret, ds.y_val_lbl),
        ("test", ds.X_test, ds.M_test, ds.y_test_ret, ds.y_test_lbl),
    ]:
        with torch.no_grad():
            pr_s, lg, _ = model(torch.from_numpy(x_arr).float().to(device), torch.from_numpy(m_arr).to(device))
            pr = pr_s.cpu().numpy() / scale
            pl = torch.argmax(lg, dim=-1).cpu().numpy()
        splits_out[sp] = {
            "regression": compute_reg_metrics_v2(yr, pr),
            "classification": compute_cls_metrics_v2(yl, pl),
        }

    # Move back to CPU so downstream CPU-only latency/stability helpers stay consistent
    model_cpu = model.to("cpu")
    return {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "ckpt_path": str(ckpt_path),
        "footprint": measure_model_footprint(model_cpu),
        "inference_test": benchmark_inference(model_cpu, ds.X_test, ds.M_test),
        "history": history,
        "splits": splits_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4D Exp 2: Stationary features + balanced classification.")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    s1 = project_root / "sim" / "fpga_features_nifty_20261126.parquet"
    s2 = project_root / "sim" / "fpga_features_nifty_20261127.parquet"

    ds = load_stationary_cross_session(
        session1_parquet=s1,
        session2_parquet=s2,
        seq_len=args.seq_len,
        horizon_steps=5,
        neutral_threshold=5e-6,
    )
    print("Stationary Cross-Session Metadata:", ds.metadata)

    # 1. Zero-Return Baseline
    zero_res = {
        sp: {
            "regression": compute_reg_metrics_v2(yr, np.zeros_like(yr)),
            "classification": compute_cls_metrics_v2(yl, np.ones_like(yl)),
        }
        for sp, yr, yl in [
            ("train", ds.y_train_ret, ds.y_train_lbl),
            ("val", ds.y_val_ret, ds.y_val_lbl),
            ("test", ds.y_test_ret, ds.y_test_lbl),
        ]
    }

    # 2. Ridge + Balanced LogisticRegression Baseline
    def _last(x: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.concatenate([x[:, -1, :], m[:, -1, :].astype(np.float32)], axis=-1)

    tr_f, va_f, te_f = _last(ds.X_train, ds.M_train), _last(ds.X_val, ds.M_val), _last(ds.X_test, ds.M_test)
    ridge = Ridge(alpha=1.0, random_state=args.seed).fit(tr_f, ds.y_train_ret)
    logreg = LogisticRegression(max_iter=500, class_weight="balanced", random_state=args.seed).fit(tr_f, ds.y_train_lbl)

    lin_res = {
        sp: {
            "regression": compute_reg_metrics_v2(yr, ridge.predict(f)),
            "classification": compute_cls_metrics_v2(yl, logreg.predict(f)),
        }
        for sp, f, yr, yl in [
            ("train", tr_f, ds.y_train_ret, ds.y_train_lbl),
            ("val", va_f, ds.y_val_ret, ds.y_val_lbl),
            ("test", te_f, ds.y_test_ret, ds.y_test_lbl),
        ]
    }

    # 3. Classical Linear SSM (Weighted CE)
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    set_deterministic(args.seed)
    c_model = ClassicalLinearSSM(feature_dim=6, state_dim=args.state_dim, num_classes=3, use_mask_channel=True)
    res_c = train_and_eval_torch_ssm(
        c_model, ds, cfg_a, args.seed,
        project_root / "sim" / "models_stationary" / f"classical_ssm_L{args.seq_len}_d{args.state_dim}_s{args.seed}.pt",
    )

    # 4. Adaptive Neural SSM (Weighted CE)
    set_deterministic(args.seed)
    mcfg = cfg_a["model"]
    a_model = AdaptiveNeuralSSM(
        feature_dim=6,
        state_dim=args.state_dim,
        proj_dim=int(mcfg["proj_dim"]),
        num_classes=3,
        dropout=float(mcfg["dropout"]),
        dt_min=float(mcfg["dt_min"]),
        dt_max=float(mcfg["dt_max"]),
        use_state_norm=bool(mcfg["use_state_norm"]),
    )
    res_a = train_and_eval_torch_ssm(
        a_model, ds, cfg_a, args.seed,
        project_root / "sim" / "models_stationary" / f"adaptive_ssm_L{args.seq_len}_d{args.state_dim}_s{args.seed}.pt",
    )

    print("\n=== STATIONARY CROSS-SESSION TEST (2026-11-27) ===")
    for name, sp_res in [
        ("Zero-Return", zero_res["test"]),
        ("Ridge+BalLogReg", lin_res["test"]),
        (f"ClassicalSSM(d={args.state_dim})", res_c["splits"]["test"]),
        (f"AdaptiveSSM(d={args.state_dim})", res_a["splits"]["test"]),
    ]:
        rg = sp_res["regression"]
        cl = sp_res["classification"]
        nz_da = f"{rg['nonzero_dir_acc']:.4f}" if rg["nonzero_dir_acc"] is not None else "undef"
        print(
            f"{name:20s} | nzDir={nz_da} cov={rg['directional_coverage']:.2f} R2={rg['r2']:.4f} "
            f"Bias={rg['mean_prediction_bias']:+.2e} RMSE={rg['rmse']:.3e} | "
            f"Acc={cl['accuracy']:.4f} F1={cl['macro_f1']:.4f} Pred={cl['pred_class_counts']}"
        )

    out_json = project_root / "sim" / "phase4d_stationary_results.json"
    out_json.write_text(
        json.dumps(
            {
                "metadata": ds.metadata,
                "zero_baseline": zero_res,
                "linear_baseline": lin_res,
                "classical_ssm": res_c,
                "adaptive_ssm": res_a,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Saved stationary results ->", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
