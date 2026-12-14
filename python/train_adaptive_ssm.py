"""
Phase 4D: Deterministic Training & Evaluation Runner for AdaptiveNeuralSSM.

Supports:
  --smoke : Run a single small experiment (L=32, d=16, seed=42) first.
  Full sweep : Run across sequence lengths (32, 64, 128), state dims (16, 32, 64),
               and multiple random seeds, selecting models strictly on validation loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from evaluate_adaptive_ssm import (
    benchmark_inference,
    evaluate_by_volatility_regime,
    evaluate_chronological_slices,
    measure_model_footprint,
)
from evaluate_classical_ssm import (
    compute_classification_metrics,
    compute_regression_metrics,
)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _predict_split(
    model: AdaptiveNeuralSSM,
    X: np.ndarray,
    M: np.ndarray,
    target_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        tx = torch.from_numpy(X).float()
        tm = torch.from_numpy(M)
        pred_scaled, logits, _ = model(tx, tm)
        pred_ret = pred_scaled.numpy() / target_scale
        pred_lbl = torch.argmax(logits, dim=-1).numpy()
    return pred_ret, pred_lbl


def train_single_adaptive_ssm(
    data: dict[str, np.ndarray],
    seq_len: int,
    state_dim: int,
    seed: int,
    cfg: dict,
    ckpt_path: Path,
    pred_path: Path,
) -> dict[str, object]:
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    scale = float(cfg["target_scale"])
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

    model = AdaptiveNeuralSSM(
        feature_dim=6,
        state_dim=state_dim,
        proj_dim=int(mcfg["proj_dim"]),
        num_classes=3,
        dropout=float(mcfg["dropout"]),
        dt_min=float(mcfg["dt_min"]),
        dt_max=float(mcfg["dt_max"]),
        use_state_norm=bool(mcfg["use_state_norm"]),
    )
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

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))

    tr_pr, tr_pl = _predict_split(model, X_tr, M_tr, scale)
    va_pr, va_pl = _predict_split(model, X_va, M_va, scale)
    te_pr, te_pl = _predict_split(model, X_te, M_te, scale)

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pred_path,
        y_test_ret=y_te_ret,
        y_test_lbl=y_te_lbl,
        pred_test_ret=te_pr,
        pred_test_lbl=te_pl,
    )

    return {
        "seq_len": seq_len,
        "state_dim": state_dim,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "ckpt_path": str(ckpt_path),
        "pred_path": str(pred_path),
        "footprint": measure_model_footprint(model),
        "inference_test": benchmark_inference(model, X_te, M_te),
        "history": history,
        "splits": {
            "train": {
                "regression": compute_regression_metrics(y_tr_ret, tr_pr),
                "classification": compute_classification_metrics(y_tr_lbl, tr_pl),
            },
            "val": {
                "regression": compute_regression_metrics(y_va_ret, va_pr),
                "classification": compute_classification_metrics(y_va_lbl, va_pl),
            },
            "test": {
                "regression": compute_regression_metrics(y_te_ret, te_pr),
                "classification": compute_classification_metrics(y_te_lbl, te_pl),
            },
        },
        "test_regimes": evaluate_by_volatility_regime(X_te, M_te, y_te_ret, y_te_lbl, te_pr, te_pl),
        "test_chronological_slices": evaluate_chronological_slices(y_te_ret, y_te_lbl, te_pr, te_pl),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4D: Train & evaluate AdaptiveNeuralSSM.")
    parser.add_argument("--smoke", action="store_true", help="Run a small initial experiment (L=32, d=16, seed=42).")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    horizon = int(cfg["horizon_steps"])
    ds_dir = project_root / "sim" / "ssm_datasets"
    model_dir = project_root / "sim" / "models_adaptive"
    pred_dir = project_root / "sim" / "predictions_adaptive"

    seq_lens = [32] if args.smoke else [int(x) for x in cfg["sequence_lengths"]]
    state_dims = [16] if args.smoke else [int(x) for x in cfg["state_dims"]]
    seeds = [int(cfg["seeds"][0])] if args.smoke else [int(x) for x in cfg["seeds"]]

    runs: list[dict[str, object]] = []
    for L in seq_lens:
        raw = np.load(ds_dir / f"ssm_dataset_L{L}_H{horizon}.npz")
        data = {k: raw[k] for k in raw.files}
        for d in state_dims:
            for seed in seeds:
                ckpt = model_dir / f"adaptive_ssm_L{L}_d{d}_s{seed}.pt"
                pred = pred_dir / f"preds_L{L}_d{d}_s{seed}.npz"
                res = train_single_adaptive_ssm(data, L, d, seed, cfg, ckpt, pred)
                runs.append(res)
                print(
                    f"[L={L}, d={d}, seed={seed}] ep={res['best_epoch']} val_loss={res['best_val_loss']:.4f} | "
                    f"val_Dir={res['splits']['val']['regression']['dir_acc']:.4f} "
                    f"test_Dir={res['splits']['test']['regression']['dir_acc']:.4f} "
                    f"test_R2={res['splits']['test']['regression']['r2']:.4f} "
                    f"test_F1={res['splits']['test']['classification']['f1_macro']:.4f}"
                )

    out_name = "phase4d_smoke_results.json" if args.smoke else "phase4d_adaptive_ssm_results.json"
    out_json = project_root / "sim" / out_name
    out_json.write_text(json.dumps({"config": cfg, "runs": runs}, indent=2), encoding="utf-8")
    print("Saved results ->", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
