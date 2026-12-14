"""
Phase 4H-A: Accounting Reconciliation & Instrument Spread Audit.

1. Reconciles Phase 4F (mid-to-mid gross return, greedy t+=5) vs Phase 4G
   (bid/ask market-order gross return, fixed t%5==0 grid) to machine precision.
2. Audits BANKNIFTY29DEC26F recorded L2 sessions (spread in bps, depth, rows)
   alongside NIFTY29DEC26F without modifying frozen Phase 4F/4G artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from market_data_adapter import load_replay_snapshots
from passive_execution_engine import PassiveConfig, simulate_session_execution
from run_phase4e_backtest import simulate_non_overlapping_trades
from run_phase4g_passive_eval import SESSION_REPLAY_DIRS, load_aligned_session_data
from walk_forward_multiday import FOLDS, audit_sessions

BANKNIFTY_REPLAY_DIRS = {
    "2026-12-02": "data/recorded_test/SHOONYA_TEST_20261202_043049/normalized",
    "2026-12-04": "data/recorded_test/SHOONYA_TEST_20261204_051925/normalized",
    "2026-12-08": "data/recorded_test/SHOONYA_TEST_20261208_073801/normalized",
}


def reconcile_4f_vs_4g(sessions_data: dict[str, dict[str, np.ndarray]]) -> dict[str, object]:
    """Reconcile Phase 4F mid-to-mid vs Phase 4G A_MARKET on identical Dec 2, 4, 8 data."""
    tau = 0.25
    reconciliation: dict[str, object] = {}

    for td, sd in sessions_data.items():
        bp, ap, mp, pred_bps = sd["bid_p0"], sd["ask_p0"], sd["mid_p"], sd["pred_bps"]
        n = len(mp)
        spread_bps = ((ap - bp) / mp) * 10000.0

        # 1. Phase 4F style (greedy t+=5, mid-to-mid)
        y_true_ret = np.zeros(n, dtype=np.float64)
        y_true_ret[:-5] = (mp[5:] - mp[:-5]) / mp[:-5]
        res_4f = simulate_non_overlapping_trades(y_true_ret[:-5], pred_bps[:-5] / 1e4, threshold_bps=tau, cost_bps=0.0, horizon=5)

        # 2. Fixed t%5==0 grid: compare mid-to-mid vs bid/ask crossing
        grid_mid_rets = []
        grid_mkt_rets = []
        grid_spread_paid = []
        for t in range(0, n - 5, 5):
            if abs(pred_bps[t]) > tau:
                side = 1.0 if pred_bps[t] > 0 else -1.0
                mid_r = side * ((mp[t + 5] - mp[t]) / mp[t]) * 10000.0
                ent_p = ap[t] if side == 1 else bp[t]
                ext_p = bp[t + 5] if side == 1 else ap[t + 5]
                mkt_r = side * ((ext_p - ent_p) / ent_p) * 10000.0
                sp_cost = ((ap[t] - bp[t]) / (2.0 * mp[t]) + (ap[t + 5] - bp[t + 5]) / (2.0 * mp[t + 5])) * 10000.0
                grid_mid_rets.append(mid_r)
                grid_mkt_rets.append(mkt_r)
                grid_spread_paid.append(sp_cost)

        # 3. Phase 4G A_MARKET (0 bps fee)
        pcfg = PassiveConfig(strategy="A_MARKET", cost_per_leg_bps=0.0, signal_thresh_bps=tau)
        res_4g = simulate_session_execution(bp, ap, sd["bid_q0"], sd["ask_q0"], mp, pred_bps, pcfg)

        mean_mid = float(np.mean(grid_mid_rets)) if grid_mid_rets else 0.0
        mean_mkt = float(np.mean(grid_mkt_rets)) if grid_mkt_rets else 0.0
        mean_sp = float(np.mean(grid_spread_paid)) if grid_spread_paid else 0.0

        reconciliation[td] = {
            "session_mean_spread_bps": float(np.mean(spread_bps)),
            "phase4f_greedy_trades": res_4f["trades"],
            "phase4f_greedy_mid_gross_bps": res_4f["avg_net_bps"],
            "fixed_grid_trades": len(grid_mid_rets),
            "fixed_grid_mid_gross_bps": mean_mid,
            "fixed_grid_spread_cost_bps": mean_sp,
            "fixed_grid_mkt_gross_bps": mean_mkt,
            "identity_residual_bps": abs((mean_mid - mean_sp) - mean_mkt),
            "phase4g_a_market_rt": res_4g["round_trips"],
            "phase4g_a_market_gross_bps": res_4g["avg_expectancy_bps"],
        }
    return reconciliation


def audit_banknifty_spreads(repo_root: Path) -> dict[str, object]:
    """Audit recorded BANKNIFTY29DEC26F L2 snapshots for spread & depth."""
    out: dict[str, object] = {}
    for td, rel in BANKNIFTY_REPLAY_DIRS.items():
        snaps = load_replay_snapshots(repo_root / rel, td, symbols=["BANKNIFTY29DEC26F"])
        if not snaps:
            out[td] = {"rows": 0}
            continue
        sp_bps = [((s.ask_prices[0] - s.bid_prices[0]) / s.mid_price) * 10000.0 for s in snaps if s.mid_price > 0 and s.ask_prices[0] > s.bid_prices[0]]
        bq0 = [s.bid_quantities[0] for s in snaps]
        aq0 = [s.ask_quantities[0] for s in snaps]
        out[td] = {
            "rows": len(snaps),
            "mean_mid": float(np.mean([s.mid_price for s in snaps])),
            "mean_spread_bps": float(np.mean(sp_bps)),
            "median_spread_bps": float(np.median(sp_bps)),
            "mean_l1_bid_qty": float(np.mean(bq0)),
            "mean_l1_ask_qty": float(np.mean(aq0)),
        }
    return out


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

    rec = reconcile_4f_vs_4g(sessions_data)
    bn_audit = audit_banknifty_spreads(repo_root)

    print("=== PHASE 4H-A: 4F vs 4G RECONCILIATION ===")
    for td, r in rec.items():
        print(
            f"  {td}: 4F_greedy(n={r['phase4f_greedy_trades']})={r['phase4f_greedy_mid_gross_bps']:+.3f}bps | "
            f"grid_mid(n={r['fixed_grid_trades']})={r['fixed_grid_mid_gross_bps']:+.3f}bps - "
            f"spread={r['fixed_grid_spread_cost_bps']:.3f}bps = mkt={r['fixed_grid_mkt_gross_bps']:+.3f}bps "
            f"(4G_A_MARKET={r['phase4g_a_market_gross_bps']:+.3f}bps, res={r['identity_residual_bps']:.4f})"
        )

    print("\n=== BANKNIFTY29DEC26F L2 AUDIT ===")
    for td, b in bn_audit.items():
        print(f"  {td}: {b}")

    out_path = sim_dir / "phase4h_audit_results.json"
    out_path.write_text(json.dumps({"reconciliation": rec, "banknifty_audit": bn_audit}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
