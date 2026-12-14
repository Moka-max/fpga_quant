"""
Phase 4G: Passive Limit-Order Execution Evaluation (Experiments A-E).

Evaluates Experiments A (Market), B (Passive), C (Passive+Cancel),
D (Passive+Adverse Shield), E (Adaptive Passive) on identical OOS sessions:
  - 2026-12-02 (Fold 1)
  - 2026-12-04 (Fold 3)
  - 2026-12-08 (Fold 4)
using the frozen H=5 AdaptiveNeuralSSM (3-seed ensemble) predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from adaptive_ssm import AdaptiveNeuralSSM
from market_data_adapter import load_replay_snapshots
from passive_execution_engine import PassiveConfig, simulate_session_execution
from walk_forward_multiday import FOLDS, SEEDS, SEQ_LEN, SESSIONS, STATE_DIM, _predict_torch, audit_sessions, build_fold_dataset

SESSION_REPLAY_DIRS = {
    "2026-12-02": "data/recorded_test/SHOONYA_TEST_20261202_043049/normalized",
    "2026-12-04": "data/recorded_test/SHOONYA_TEST_20261204_051925/normalized",
    "2026-12-08": "data/recorded_test/SHOONYA_TEST_20261208_073801/normalized",
}

STRATEGIES = ["A_MARKET", "B_PASSIVE", "C_CANCEL", "D_ADV_SHIELD", "E_ADAPTIVE"]
COSTS_RT_BPS = {
    "gross_0bps": 0.0,
    "prop_fo_2.19bps": 2.19,
    "stt_nov2026_5.672bps": 5.672,
    "stress_10bps": 10.0,
}


def load_aligned_session_data(
    repo_root: Path,
    project_root: Path,
    fold_cfg: dict,
    seq_cache: dict,
    cfg_a: dict,
) -> dict[str, np.ndarray]:
    """Load exact L1 bid/ask prices & quantities aligned with AdaptiveSSM OOS predictions."""
    f_id = fold_cfg["fold"]
    te_date = fold_cfg["test_date"]
    sim_dir = project_root / "sim"
    scale = float(cfg_a["target_scale"])
    mcfg = cfg_a["model"]

    ds = build_fold_dataset(fold_cfg["train_dates"], te_date, seq_cache)

    # 3-seed AdaptiveNeuralSSM ensemble predictions (in bps)
    preds = []
    for seed in SEEDS:
        a_model = AdaptiveNeuralSSM(
            feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
            num_classes=3, dropout=float(mcfg["dropout"]),
            dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
            use_state_norm=bool(mcfg["use_state_norm"]),
        )
        a_model.load_state_dict(torch.load(sim_dir / "models_wf" / f"adaptive_f{f_id}_s{seed}.pt", map_location="cpu", weights_only=True))
        pr_a, _ = _predict_torch(a_model, ds.X_test, ds.M_test, scale)
        preds.append(pr_a * 1e4)
    pred_bps = np.mean(preds, axis=0)

    # Load raw OrderBookSnapshots for L1 bid/ask prices & depths
    snaps = load_replay_snapshots(repo_root / SESSION_REPLAY_DIRS[te_date], te_date, symbols=["NIFTY29DEC26F"])
    # Align: _build_split_sequences starts at t = SEQ_LEN - 1 and stops at len(snaps) - HORIZON - 1
    start = SEQ_LEN - 1
    end = start + len(pred_bps)
    aligned_snaps = snaps[start:end]
    if len(aligned_snaps) != len(pred_bps):
        raise RuntimeError(f"{te_date}: aligned_snaps={len(aligned_snaps)} != pred_bps={len(pred_bps)}")

    return {
        "bid_p0": np.asarray([s.bid_prices[0] for s in aligned_snaps], dtype=np.float64),
        "ask_p0": np.asarray([s.ask_prices[0] for s in aligned_snaps], dtype=np.float64),
        "bid_q0": np.asarray([s.bid_quantities[0] for s in aligned_snaps], dtype=np.float64),
        "ask_q0": np.asarray([s.ask_quantities[0] for s in aligned_snaps], dtype=np.float64),
        "mid_p": np.asarray([s.mid_price for s in aligned_snaps], dtype=np.float64),
        "pred_bps": pred_bps,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    sim_dir = project_root / "sim"
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))

    _, seq_cache = audit_sessions(sim_dir)
    eval_folds = [f for f in FOLDS if f["test_date"] in SESSION_REPLAY_DIRS]

    sessions_data = {
        f["test_date"]: load_aligned_session_data(repo_root, project_root, f, seq_cache, cfg_a)
        for f in eval_folds
    }

    # 1. Core Comparison: Experiments A-E across all 4 cost scenarios (baseline params)
    core_results: dict[str, object] = {}
    for cname, rt_bps in COSTS_RT_BPS.items():
        core_results[cname] = {}
        for strat in STRATEGIES:
            per_sess = {}
            tot_pnl = 0.0
            tot_rt = 0
            tot_placed = 0
            tot_filled = 0
            for td, sd in sessions_data.items():
                pcfg = PassiveConfig(strategy=strat, cost_per_leg_bps=rt_bps / 2.0)
                res = simulate_session_execution(
                    sd["bid_p0"], sd["ask_p0"], sd["bid_q0"], sd["ask_q0"], sd["mid_p"], sd["pred_bps"], pcfg
                )
                per_sess[td] = res
                tot_pnl += res["net_pnl_bps"]
                tot_rt += res["round_trips"]
                tot_placed += res["orders_placed"]
                tot_filled += res["orders_filled"]
            core_results[cname][strat] = {
                "per_session": per_sess,
                "pooled": {
                    "orders_placed": tot_placed,
                    "orders_filled": tot_filled,
                    "fill_rate": tot_filled / max(1, tot_placed),
                    "round_trips": tot_rt,
                    "net_pnl_bps": tot_pnl,
                    "avg_expectancy_bps": tot_pnl / max(1, tot_rt),
                },
            }
            if cname in ("gross_0bps", "prop_fo_2.19bps", "stt_nov2026_5.672bps"):
                pl = core_results[cname][strat]["pooled"]
                print(
                    f"[{cname:20s} | {strat:12s}] placed={pl['orders_placed']:5d} fill={pl['fill_rate']:.2%} "
                    f"RT={pl['round_trips']:4d} netPnL={pl['net_pnl_bps']:+8.1f}bps exp={pl['avg_expectancy_bps']:+.3f}bps"
                )

    # 2. Sensitivity Sweep on Strategy E_ADAPTIVE at Prop F&O (2.19 bps RT)
    sensitivity = []
    for q_off in [0, 1]:
        for q_frac in [0.25, 0.50, 0.75]:
            for p_fill in [0.5, 1.0]:
                for max_inv in [1, 3]:
                    tot_pnl, tot_rt = 0.0, 0
                    for td, sd in sessions_data.items():
                        pcfg = PassiveConfig(
                            strategy="E_ADAPTIVE",
                            cost_per_leg_bps=2.19 / 2.0,
                            quote_offset_ticks=q_off,
                            queue_fraction=q_frac,
                            partial_fill_ratio=p_fill,
                            max_inventory=max_inv,
                        )
                        res = simulate_session_execution(
                            sd["bid_p0"], sd["ask_p0"], sd["bid_q0"], sd["ask_q0"], sd["mid_p"], sd["pred_bps"], pcfg
                        )
                        tot_pnl += res["net_pnl_bps"]
                        tot_rt += res["round_trips"]
                    sensitivity.append({
                        "quote_offset_ticks": q_off,
                        "queue_fraction": q_frac,
                        "partial_fill_ratio": p_fill,
                        "max_inventory": max_inv,
                        "round_trips": tot_rt,
                        "net_pnl_bps": tot_pnl,
                        "avg_expectancy_bps": tot_pnl / max(1, tot_rt),
                    })

    out_path = sim_dir / "phase4g_passive_results.json"
    out_path.write_text(json.dumps({"core": core_results, "sensitivity_E_2.19bps": sensitivity}, indent=2), encoding="utf-8")
    print("Saved Phase 4G results ->", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
