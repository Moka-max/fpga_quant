"""
Phase 4E (P0): Transaction-Cost-Aware Economic Validation & Backtest.

Evaluates saved Walk-Forward checkpoints (`sim/models_wf/`) on the 4 December
evaluation sessions (2026-12-02, 12-03 [SMALL], 12-04, 12-08) under:
  - Non-overlapping H=5 holding periods (enter at t, exit at t+5)
  - Confidence thresholds tau in [0.0, 0.5, 1.0, 1.5, 2.0] bps
  - Cost scenarios: 0.0 bps (Gross), 2.19 bps (Prop F&O), 5.67 bps (Nov 2026 STT), 10.0 bps (Stress)

Reports OOS IC, trades, turnover, avg trade return, Profit Factor, Max Drawdown,
Net Sharpe, and Sortino ratio.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from classical_ssm import ClassicalLinearSSM
from walk_forward_multiday import FOLDS, SEEDS, SEQ_LEN, STATE_DIM, _predict_torch, audit_sessions, build_fold_dataset

COST_SCENARIOS_BPS = {
    "gross_0bps": 0.0,
    "prop_fo_2.19bps": 2.19,
    "stt_nov2026_5.67bps": 5.672,
    "stress_10bps": 10.0,
}

THRESHOLDS_BPS = [0.0, 0.5, 1.0, 1.5, 2.0]


def simulate_non_overlapping_trades(
    y_true_ret: np.ndarray,
    pred_ret: np.ndarray,
    threshold_bps: float,
    cost_bps: float,
    horizon: int = 5,
) -> dict[str, float | int]:
    """Simulate non-overlapping H-step directional trades when |pred_ret_bps| > threshold_bps."""
    pred_bps = pred_ret * 1e4
    true_bps = y_true_ret * 1e4
    n = len(pred_bps)

    trade_rets_net: list[float] = []
    t = 0
    while t < n:
        if abs(pred_bps[t]) > threshold_bps:
            side = 1.0 if pred_bps[t] > 0.0 else -1.0
            net_bps = side * true_bps[t] - cost_bps
            trade_rets_net.append(net_bps)
            t += horizon  # non-overlapping hold
        else:
            t += 1

    num_trades = len(trade_rets_net)
    if num_trades == 0:
        return {
            "trades": 0,
            "turnover_pct": 0.0,
            "avg_net_bps": 0.0,
            "total_net_bps": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_dd_bps": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
        }

    arr = np.asarray(trade_rets_net, dtype=np.float64)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = eq - peak
    max_dd = float(np.min(dd))

    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    pf = float(np.sum(wins) / abs(np.sum(losses))) if len(losses) > 0 and np.sum(losses) != 0 else (99.9 if len(wins) > 0 else 0.0)

    std = float(np.std(arr, ddof=1)) if num_trades > 1 else 0.0
    down_std = float(np.std(arr[arr < 0.0], ddof=1)) if len(losses) > 1 else 0.0
    # Annualize roughly by sqrt(trades_per_year) or report per-trade Sharpe/Sortino * sqrt(N)
    sharpe = float((np.mean(arr) / std) * np.sqrt(num_trades)) if std > 1e-12 else 0.0
    sortino = float((np.mean(arr) / down_std) * np.sqrt(num_trades)) if down_std > 1e-12 else 0.0

    return {
        "trades": int(num_trades),
        "turnover_pct": float((num_trades * horizon / n) * 100.0),
        "avg_net_bps": float(np.mean(arr)),
        "total_net_bps": float(np.sum(arr)),
        "win_rate": float(np.mean(arr > 0.0)),
        "profit_factor": pf,
        "max_dd_bps": max_dd,
        "sharpe": sharpe,
        "sortino": sortino,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    sim_dir = project_root / "sim"
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))
    scale = float(cfg_a["target_scale"])
    mcfg = cfg_a["model"]

    _, seq_cache = audit_sessions(sim_dir)

    pooled_y: list[np.ndarray] = []
    pooled_c: dict[int, list[np.ndarray]] = {s: [] for s in SEEDS}
    pooled_a: dict[int, list[np.ndarray]] = {s: [] for s in SEEDS}

    for fold_cfg in FOLDS:
        f_id = fold_cfg["fold"]
        te_date = fold_cfg["test_date"]
        if te_date == "2026-12-03":
            continue  # Exclude small-sample 621-row session from pooled economic backtest
        ds = build_fold_dataset(fold_cfg["train_dates"], te_date, seq_cache)
        pooled_y.append(ds.y_test_ret)

        for seed in SEEDS:
            c_model = ClassicalLinearSSM(feature_dim=6, state_dim=STATE_DIM, num_classes=3, use_mask_channel=True)
            c_model.load_state_dict(torch.load(sim_dir / "models_wf" / f"classical_f{f_id}_s{seed}.pt", map_location="cpu", weights_only=True))
            pr_c, _ = _predict_torch(c_model, ds.X_test, ds.M_test, scale)
            pooled_c[seed].append(pr_c)

            a_model = AdaptiveNeuralSSM(
                feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
                num_classes=3, dropout=float(mcfg["dropout"]),
                dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
                use_state_norm=bool(mcfg["use_state_norm"]),
            )
            a_model.load_state_dict(torch.load(sim_dir / "models_wf" / f"adaptive_f{f_id}_s{seed}.pt", map_location="cpu", weights_only=True))
            pr_a, _ = _predict_torch(a_model, ds.X_test, ds.M_test, scale)
            pooled_a[seed].append(pr_a)

    y_all = np.concatenate(pooled_y)
    # Ensemble mean across 3 seeds for cleaner signal-to-noise evaluation
    pr_c_ens = np.mean([np.concatenate(pooled_c[s]) for s in SEEDS], axis=0)
    pr_a_ens = np.mean([np.concatenate(pooled_a[s]) for s in SEEDS], axis=0)

    ic_c = float(np.corrcoef(y_all, pr_c_ens)[0, 1])
    ic_a = float(np.corrcoef(y_all, pr_a_ens)[0, 1])
    print(f"Pooled OOS IC (n={len(y_all)}): Classical={ic_c:+.4f} | Adaptive={ic_a:+.4f}")

    results = {"n_obs": int(len(y_all)), "oos_ic": {"classical": ic_c, "adaptive": ic_a}, "grid": {}}
    for tau in THRESHOLDS_BPS:
        results["grid"][f"tau_{tau}bps"] = {}
        for cname, cbps in COST_SCENARIOS_BPS.items():
            rc = simulate_non_overlapping_trades(y_all, pr_c_ens, tau, cbps)
            ra = simulate_non_overlapping_trades(y_all, pr_a_ens, tau, cbps)
            results["grid"][f"tau_{tau}bps"][cname] = {"classical": rc, "adaptive": ra}
            if cname in ("gross_0bps", "prop_fo_2.19bps", "stt_nov2026_5.67bps"):
                print(
                    f"[tau={tau:.1f}bps | {cname:20s}] "
                    f"Classical: tr={rc['trades']:4d} avg={rc['avg_net_bps']:+.3f}bps PF={rc['profit_factor']:.2f} DD={rc['max_dd_bps']:.1f} | "
                    f"Adaptive: tr={ra['trades']:4d} avg={ra['avg_net_bps']:+.3f}bps PF={ra['profit_factor']:.2f} DD={ra['max_dd_bps']:.1f}"
                )

    out_path = sim_dir / "phase4e_backtest_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved Phase 4E backtest results ->", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
