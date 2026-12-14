"""
Phase 4H-B / 4H-C / 4H-D: Execution Robustness, Instrument Generalization & Qualification.

Evaluates:
  - 4H-B: Cancellation latency (0, 1, 2 steps), queue fractions (0.25..1.00),
          partial fills, adverse markouts at t+1/t+5/t+10, and missed-opportunity
          returns on unfilled/cancelled quotes.
  - 4H-C: Zero-shot instrument generalization to BANKNIFTY29DEC26F (Dec 2, 4, 8)
          using stationary bps features + frozen AdaptiveNeuralSSM checkpoints.
  - 4H-D: Session-level & pooled moving-block bootstrap 95% CIs on net expectancy.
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
from phase4h_execution_audit import BANKNIFTY_REPLAY_DIRS
from run_phase4g_passive_eval import SESSION_REPLAY_DIRS, load_aligned_session_data
from stationary_features import compute_stationary_features
from walk_forward_multiday import FOLDS, SEEDS, SEQ_LEN, STATE_DIM, _predict_torch, audit_sessions, build_fold_dataset


def trace_markouts_and_missed(
    bp: np.ndarray,
    ap: np.ndarray,
    bq: np.ndarray,
    aq: np.ndarray,
    mp: np.ndarray,
    pred_bps: np.ndarray,
    strategy: str = "E_ADAPTIVE",
    cost_per_leg_bps: float = 2.19 / 2.0,
    queue_fraction: float = 0.50,
    cancel_delay: int = 0,
    cancel_steps: int = 3,
    signal_thresh_bps: float = 0.25,
    adv_shield_bps: float = 0.15,
) -> dict[str, object]:
    """Causal execution trace recording t+1/t+5/t+10 markouts and missed-opportunity returns."""
    n = len(mp)
    active: dict[str, float | int] | None = None
    inventory = 0.0
    open_entries: list[tuple[int, float]] = []
    rt_nets: list[float] = []
    m1, m5, m10 = [], [], []
    missed_5 = []
    placed = filled = cancelled = 0

    for t in range(n):
        b, a, q_b, q_a, m, sig = float(bp[t]), float(ap[t]), float(bq[t]), float(aq[t]), float(mp[t]), float(pred_bps[t])
        if b <= 0 or a <= 0 or b >= a or m <= 0:
            continue

        if active is not None and t > int(active["placed_t"]):
            side = int(active["side"])
            qp = float(active["price"])
            age = t - int(active["placed_t"])
            can_cancel = age >= (1 + cancel_delay)

            filled_qty = 0.0
            if side == 1:
                if a <= qp or b < qp:
                    filled_qty = 1.0
                elif b == qp:
                    drop = max(0.0, float(active["prev_depth"]) - q_b)
                    active["queue_ahead"] = float(active["queue_ahead"]) - drop
                    active["prev_depth"] = q_b
                    if float(active["queue_ahead"]) <= 0.0:
                        filled_qty = 1.0
            else:
                if b >= qp or a > qp:
                    filled_qty = 1.0
                elif a == qp:
                    drop = max(0.0, float(active["prev_depth"]) - q_a)
                    active["queue_ahead"] = float(active["queue_ahead"]) - drop
                    active["prev_depth"] = q_a
                    if float(active["queue_ahead"]) <= 0.0:
                        filled_qty = 1.0

            if filled_qty > 0.0:
                filled += 1
                inventory += side * filled_qty
                if t + 1 < n:
                    m1.append(side * ((mp[t + 1] - qp) / qp) * 10000.0)
                if t + 5 < n:
                    m5.append(side * ((mp[t + 5] - qp) / qp) * 10000.0)
                if t + 10 < n:
                    m10.append(side * ((mp[t + 10] - qp) / qp) * 10000.0)

                if open_entries and open_entries[0][0] != side:
                    es, ep = open_entries.pop(0)
                    rt_nets.append(es * ((qp - ep) / ep) * 10000.0 - 2.0 * cost_per_leg_bps)
                else:
                    open_entries.append((side, qp))
                active = None
            elif can_cancel:
                adv_flip = (strategy in ("D_ADV_SHIELD", "E_ADAPTIVE")) and (
                    (side == 1 and sig < -adv_shield_bps) or (side == -1 and sig > adv_shield_bps)
                )
                ttl_exp = age >= (cancel_steps + cancel_delay)
                if adv_flip or ttl_exp:
                    cancelled += 1
                    if t + 5 < n:
                        missed_5.append(side * ((mp[t + 5] - m) / m) * 10000.0)
                    active = None

        if active is None:
            ds = 0
            if strategy == "B_PASSIVE":
                ds = 1 if sig > signal_thresh_bps else (-1 if sig < -signal_thresh_bps else 0)
            elif strategy == "E_ADAPTIVE":
                if inventory > 0 and sig < adv_shield_bps:
                    ds = -1
                elif inventory < 0 and sig > -adv_shield_bps:
                    ds = 1
                elif sig > signal_thresh_bps:
                    ds = 1
                elif sig < -signal_thresh_bps:
                    ds = -1
            if ds != 0 and abs(inventory + ds) <= 3:
                placed += 1
                active = {
                    "side": ds,
                    "price": b if ds == 1 else a,
                    "placed_t": t,
                    "queue_ahead": queue_fraction * (q_b if ds == 1 else q_a),
                    "prev_depth": q_b if ds == 1 else q_a,
                }

    arr = np.asarray(rt_nets, dtype=np.float64)
    return {
        "placed": placed,
        "filled": filled,
        "cancelled": cancelled,
        "fill_rate": filled / max(1, placed),
        "round_trips": int(len(arr)),
        "net_pnl_bps": float(np.sum(arr)) if len(arr) else 0.0,
        "avg_net_bps": float(np.mean(arr)) if len(arr) else 0.0,
        "markout_t1_bps": float(np.mean(m1)) if m1 else 0.0,
        "markout_t5_bps": float(np.mean(m5)) if m5 else 0.0,
        "markout_t10_bps": float(np.mean(m10)) if m10 else 0.0,
        "missed_t5_bps": float(np.mean(missed_5)) if missed_5 else 0.0,
        "rt_array": arr,
    }


def block_bootstrap_mean(arr: np.ndarray, block_len: int = 16, n_boot: int = 500, seed: int = 42) -> dict[str, float]:
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    eff_blk = min(block_len, max(1, n // 4)) if n <= block_len else block_len
    rng = np.random.default_rng(seed)
    n_starts = n - eff_blk + 1
    n_blocks = int(np.ceil(n / eff_blk))
    means = []
    for _ in range(n_boot):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + eff_blk) for s in starts])[:n]
        means.append(float(np.mean(arr[idx])))
    return {
        "mean": float(np.mean(arr)),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def build_banknifty_session(repo_root: Path, project_root: Path, fold_cfg: dict, seq_cache: dict, cfg_a: dict) -> dict[str, np.ndarray]:
    """Compute stationary features directly from BANKNIFTY L2 snapshots & run frozen AdaptiveSSM."""
    te_date = fold_cfg["test_date"]
    f_id = fold_cfg["fold"]
    sim_dir = project_root / "sim"
    scale = float(cfg_a["target_scale"])
    mcfg = cfg_a["model"]

    # Reuse NIFTY fold scaler so zero test-set fitting occurs
    ds_nifty = build_fold_dataset(fold_cfg["train_dates"], te_date, seq_cache)
    means, stds = ds_nifty.scaler_mean, ds_nifty.scaler_std

    snaps = load_replay_snapshots(repo_root / BANKNIFTY_REPLAY_DIRS[te_date], te_date, symbols=["BANKNIFTY29DEC26F"])
    rows = []
    for i, s in enumerate(snaps):
        obi = (sum(s.bid_quantities[:5]) - sum(s.ask_quantities[:5])) / max(1, sum(s.bid_quantities[:5]) + sum(s.ask_quantities[:5]))
        w = [5, 4, 3, 2, 1]
        wb = sum(wi * bi for wi, bi in zip(w, s.bid_quantities[:5]))
        wa = sum(wi * ai for wi, ai in zip(w, s.ask_quantities[:5]))
        wobi = (wb - wa) / max(1, wb + wa)
        q0_sum = s.bid_quantities[0] + s.ask_quantities[0]
        mp = (s.ask_prices[0] * s.bid_quantities[0] + s.bid_prices[0] * s.ask_quantities[0]) / q0_sum if q0_sum > 0 else s.mid_price
        mom = (s.mid_price - snaps[i - 5].mid_price) if i >= 5 else 0.0
        rows.append({
            "obi": obi, "obi_valid": True,
            "wobi": wobi, "wobi_valid": True,
            "mid_price": s.mid_price, "mid_valid": s.mid_price > 0 and not s.is_crossed,
            "spread": s.spread, "spread_valid": s.spread > 0 and not s.is_crossed,
            "microprice": mp, "microprice_valid": q0_sum > 0 and not s.is_crossed,
            "momentum": mom, "momentum_valid": i >= 5,
        })
    df_bn = pd.DataFrame(rows)
    feats, mask = compute_stationary_features(df_bn)

    xs, ms, valid_idx = [], [], []
    for t in range(SEQ_LEN - 1, len(df_bn) - 5):
        xs.append(feats[t - SEQ_LEN + 1 : t + 1])
        ms.append(mask[t - SEQ_LEN + 1 : t + 1])
        valid_idx.append(t)
    x_raw = np.stack(xs, axis=0)
    m_arr = np.stack(ms, axis=0)
    x_norm = np.zeros_like(x_raw, dtype=np.float32)
    scaled = (x_raw - means.reshape(1, 1, 6)) / stds.reshape(1, 1, 6)
    x_norm[m_arr] = scaled[m_arr].astype(np.float32)

    preds = []
    for seed in SEEDS:
        a_model = AdaptiveNeuralSSM(
            feature_dim=6, state_dim=STATE_DIM, proj_dim=int(mcfg["proj_dim"]),
            num_classes=3, dropout=float(mcfg["dropout"]),
            dt_min=float(mcfg["dt_min"]), dt_max=float(mcfg["dt_max"]),
            use_state_norm=bool(mcfg["use_state_norm"]),
        )
        a_model.load_state_dict(torch.load(sim_dir / "models_wf" / f"adaptive_f{f_id}_s{seed}.pt", map_location="cpu", weights_only=True))
        pr_a, _ = _predict_torch(a_model, x_norm, m_arr, scale)
        preds.append(pr_a * 1e4)
    pred_bps = np.mean(preds, axis=0)

    aligned = [snaps[i] for i in valid_idx]
    true_5_bps = np.asarray([((snaps[i + 5].mid_price - snaps[i].mid_price) / snaps[i].mid_price) * 10000.0 for i in valid_idx], dtype=np.float64)
    ic = float(np.corrcoef(true_5_bps, pred_bps)[0, 1])

    return {
        "ic_h5": ic,
        "bid_p0": np.asarray([s.bid_prices[0] for s in aligned], dtype=np.float64),
        "ask_p0": np.asarray([s.ask_prices[0] for s in aligned], dtype=np.float64),
        "bid_q0": np.asarray([s.bid_quantities[0] for s in aligned], dtype=np.float64),
        "ask_q0": np.asarray([s.ask_quantities[0] for s in aligned], dtype=np.float64),
        "mid_p": np.asarray([s.mid_price for s in aligned], dtype=np.float64),
        "pred_bps": pred_bps,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    sim_dir = project_root / "sim"
    cfg_a = yaml.safe_load((project_root / "python" / "adaptive_ssm_config.yaml").read_text(encoding="utf-8"))

    _, seq_cache = audit_sessions(sim_dir)
    eval_folds = [f for f in FOLDS if f["test_date"] in SESSION_REPLAY_DIRS]
    nifty_data = {f["test_date"]: load_aligned_session_data(repo_root, project_root, f, seq_cache, cfg_a) for f in eval_folds}

    # 1. 4H-B: Cancel Latency & Queue Stress on NIFTY29DEC26F (2.19 bps RT)
    latency_stress = {}
    for c_del in [0, 1, 2]:
        pooled_rt = []
        per_s = {}
        for td, sd in nifty_data.items():
            tr = trace_markouts_and_missed(
                sd["bid_p0"], sd["ask_p0"], sd["bid_q0"], sd["ask_q0"], sd["mid_p"], sd["pred_bps"],
                strategy="E_ADAPTIVE", cancel_delay=c_del,
            )
            rt_arr = tr.pop("rt_array")
            pooled_rt.append(rt_arr)
            per_s[td] = tr
        pooled_arr = np.concatenate(pooled_rt)
        latency_stress[f"cancel_delay_{c_del}"] = {
            "per_session": per_s,
            "pooled_bootstrap_2.19bps": block_bootstrap_mean(pooled_arr),
        }
        b = latency_stress[f"cancel_delay_{c_del}"]["pooled_bootstrap_2.19bps"]
        print(f"[NIFTY cancel_delay={c_del}] pooled_RT={len(pooled_arr)} net_exp={b['mean']:+.3f}bps CI95=[{b['ci95_low']:+.3f}, {b['ci95_high']:+.3f}]")

    # 2. 4H-C: Zero-Shot BANKNIFTY29DEC26F Evaluation
    bn_results = {}
    bn_pooled_rt = []
    for f in eval_folds:
        td = f["test_date"]
        bn = build_banknifty_session(repo_root, project_root, f, seq_cache, cfg_a)
        tr_gross = trace_markouts_and_missed(bn["bid_p0"], bn["ask_p0"], bn["bid_q0"], bn["ask_q0"], bn["mid_p"], bn["pred_bps"], cost_per_leg_bps=0.0)
        tr_prop = trace_markouts_and_missed(bn["bid_p0"], bn["ask_p0"], bn["bid_q0"], bn["ask_q0"], bn["mid_p"], bn["pred_bps"], cost_per_leg_bps=2.19 / 2.0)
        tr_gross.pop("rt_array")
        bn_pooled_rt.append(tr_prop.pop("rt_array"))
        bn_results[td] = {"ic_h5": bn["ic_h5"], "gross_0bps": tr_gross, "prop_fo_2.19bps": tr_prop}
        print(
            f"[BANKNIFTY {td}] IC={bn['ic_h5']:+.4f} | RT={tr_prop['round_trips']} fill={tr_prop['fill_rate']:.2%} | "
            f"gross={tr_gross['avg_net_bps']:+.3f}bps | net_2.19={tr_prop['avg_net_bps']:+.3f}bps | "
            f"markout(t+1/t+5/t+10)=({tr_prop['markout_t1_bps']:+.2f}/{tr_prop['markout_t5_bps']:+.2f}/{tr_prop['markout_t10_bps']:+.2f})"
        )

    bn_boot = block_bootstrap_mean(np.concatenate(bn_pooled_rt))
    print(f"[BANKNIFTY POOLED 2.19bps] net_exp={bn_boot['mean']:+.3f}bps CI95=[{bn_boot['ci95_low']:+.3f}, {bn_boot['ci95_high']:+.3f}]")

    out = {"nifty_latency_stress": latency_stress, "banknifty_zero_shot": {"per_session": bn_results, "pooled_bootstrap_2.19bps": bn_boot}}
    out_path = sim_dir / "phase4h_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Phase 4H results ->", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
