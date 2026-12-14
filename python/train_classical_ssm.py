"""
Phase 4C: Deterministic Training & Evaluation Runner for Classical Linear SSM.

Trains ClassicalLinearSSM across configurable sequence lengths (32, 64, 128)
and latent state dimensions (8, 16, 32), selects best checkpoints exclusively
using validation loss, compares against Zero-Return and Linear baselines,
and saves weights + JSON results.
"""

from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from classical_ssm import ClassicalLinearSSM
from evaluate_classical_ssm import (
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_linear_baseline,
    evaluate_zero_baseline,
)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _eval_model_split(
    model: ClassicalLinearSSM,
    X: np.ndarray,
    M: np.ndarray,
    y_ret: np.ndarray,
    y_lbl: np.ndarray,
    target_scale: float,
) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        tx = torch.from_numpy(X).float()
        tm = torch.from_numpy(M)
        pred_scaled, logits, _ = model(tx, tm)
        pred_ret = pred_scaled.numpy() / target_scale
        pred_lbl = torch.argmax(logits, dim=-1).numpy()
    return {
        "regression": compute_regression_metrics(y_ret, pred_ret),
        "classification": compute_classification_metrics(y_lbl, pred_lbl),
    }


def train_single_ssm(
    data: dict[str, np.ndarray],
    state_dim: int,
    cfg: dict,
    ckpt_path: Path,
) -> dict[str, object]:
    tcfg = cfg["training"]
    scale = float(cfg["target_scale"])
    seed = int(cfg["seed"])
    set_deterministic(seed)

    X_tr, M_tr = data["X_train"], data["X_train_mask"]
    y_tr_ret, y_tr_lbl = data["y_train_ret"], data["y_train_lbl"]
    X_va, M_va = data["X_val"], data["X_val_mask"]
    y_va_ret, y_va_lbl = data["y_val_ret"], data["y_val_lbl"]
    X_te, M_te = data["X_test"], data["X_test_mask"]
    y_te_ret, y_te_lbl = data["y_test_ret"], data["y_test_lbl"]

    tr_ds = TensorDataset(
        torch.from_numpy(X_tr).float(),
        torch.from_numpy(M_tr),
        torch.from_numpy(y_tr_ret * scale).float(),
        torch.from_numpy(y_tr_lbl).long(),
    )
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, generator=gen)

    model = ClassicalLinearSSM(feature_dim=6, state_dim=state_dim, num_classes=3, use_mask_channel=True)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    mse_fn = nn.MSELoss()
    ce_fn = nn.CrossEntropyLoss()
    cls_w = float(tcfg["cls_loss_weight"])
    grad_clip = float(tcfg["grad_clip"])

    best_val_loss = float("inf")
    best_epoch = 0
    patience = int(tcfg["patience"])
    no_improve = 0
    history: list[dict[str, float]] = []

    tx_va = torch.from_numpy(X_va).float()
    tm_va = torch.from_numpy(M_va)
    ty_va_r = torch.from_numpy(y_va_ret * scale).float()
    ty_va_l = torch.from_numpy(y_va_lbl).long()

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for bx, bm, by_r, by_l in tr_loader:
            opt.zero_grad()
            pr, logits, _ = model(bx, bm)
            loss = mse_fn(pr, by_r) + cls_w * ce_fn(logits, by_l)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(bx)
            tr_n += len(bx)

        model.eval()
        with torch.no_grad():
            va_pr, va_logits, _ = model(tx_va, tm_va)
            va_loss = float((mse_fn(va_pr, ty_va_r) + cls_w * ce_fn(va_logits, ty_va_l)).item())

        tr_loss = tr_loss_sum / max(1, tr_n)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})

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

    # Load best validation checkpoint before evaluating Train, Val, Test
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    return {
        "state_dim": state_dim,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "ckpt_path": str(ckpt_path),
        "history": history,
        "splits": {
            "train": _eval_model_split(model, X_tr, M_tr, y_tr_ret, y_tr_lbl, scale),
            "val": _eval_model_split(model, X_va, M_va, y_va_ret, y_va_lbl, scale),
            "test": _eval_model_split(model, X_te, M_te, y_te_ret, y_te_lbl, scale),
        },
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    cfg_path = project_root / "python" / "ssm_experiment_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    horizon = int(cfg["horizon_steps"])
    ds_dir = project_root / "sim" / "ssm_datasets"
    model_dir = project_root / "sim" / "models"
    results: dict[str, object] = {"config": cfg, "experiments": {}}

    for seq_len in cfg["sequence_lengths"]:
        npz_path = ds_dir / f"ssm_dataset_L{seq_len}_H{horizon}.npz"
        raw = np.load(npz_path)
        data = {k: raw[k] for k in raw.files}

        zero_res = {
            "train": evaluate_zero_baseline(data["y_train_ret"], data["y_train_lbl"]),
            "val": evaluate_zero_baseline(data["y_val_ret"], data["y_val_lbl"]),
            "test": evaluate_zero_baseline(data["y_test_ret"], data["y_test_lbl"]),
        }
        lin_res = evaluate_linear_baseline(
            data["X_train"], data["X_train_mask"], data["y_train_ret"], data["y_train_lbl"],
            data["X_val"], data["X_val_mask"], data["y_val_ret"], data["y_val_lbl"],
            data["X_test"], data["X_test_mask"], data["y_test_ret"], data["y_test_lbl"],
            seed=int(cfg["seed"]),
        )

        ssm_runs = []
        for d in cfg["state_dims"]:
            ckpt = model_dir / f"classical_ssm_L{seq_len}_d{d}.pt"
            run_res = train_single_ssm(data, state_dim=int(d), cfg=cfg, ckpt_path=ckpt)
            ssm_runs.append(run_res)
            print(
                f"[L={seq_len}, d={d}] best_ep={run_res['best_epoch']} val_loss={run_res['best_val_loss']:.4f} | "
                f"val_RMSE={run_res['splits']['val']['regression']['rmse']:.6e} "
                f"val_F1={run_res['splits']['val']['classification']['f1_macro']:.4f} | "
                f"test_RMSE={run_res['splits']['test']['regression']['rmse']:.6e} "
                f"test_F1={run_res['splits']['test']['classification']['f1_macro']:.4f}"
            )

        best_run = min(ssm_runs, key=lambda r: r["best_val_loss"])
        results["experiments"][f"L{seq_len}"] = {
            "zero_baseline": zero_res,
            "linear_baseline": lin_res,
            "ssm_runs": ssm_runs,
            "best_state_dim_by_val": best_run["state_dim"],
        }

    out_json = project_root / "sim" / "phase4c_classical_ssm_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved Phase 4C results ->", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
