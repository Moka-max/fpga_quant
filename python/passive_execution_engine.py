"""
Phase 4G: Passive Limit-Order Execution Simulator (No Look-Ahead).

Implements all 8 architectural components:
  1. Limit Order Engine        (bid/ask quote placement)
  2. Queue Position Model      (queue_ahead = queue_fraction * resting_depth)
  3. Fill Simulator            (full & partial fills from L2 price/depth transitions)
  4. Cancellation Engine       (stale quote timeout & adverse-flip cancellation)
  5. Adverse Selection Detector(post-fill markout & toxic-flow shielding)
  6. Inventory Manager         (hard position limits & inventory-skewed quoting)
  7. Execution Cost Analyzer   (per-leg statutory fees + spread capture/cost)
  8. Performance Evaluator     (net PnL, expectancy, Sharpe, Sortino, DD, fill rate)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PassiveConfig:
    strategy: str               # "A_MARKET", "B_PASSIVE", "C_CANCEL", "D_ADV_SHIELD", "E_ADAPTIVE"
    cost_per_leg_bps: float     # e.g. 1.095 for 2.19 bps RT, 2.836 for 5.672 bps RT
    signal_thresh_bps: float = 0.25
    adv_shield_bps: float = 0.15
    quote_offset_ticks: int = 0
    tick_size: float = 0.05
    queue_fraction: float = 0.50
    partial_fill_ratio: float = 1.0
    cancel_steps: int = 3
    max_hold_steps: int = 5
    max_inventory: int = 3


def simulate_session_execution(
    bid_p0: np.ndarray,
    ask_p0: np.ndarray,
    bid_q0: np.ndarray,
    ask_q0: np.ndarray,
    mid_p: np.ndarray,
    pred_bps: np.ndarray,
    cfg: PassiveConfig,
) -> dict[str, float | int]:
    """Run causal, bar-by-bar execution simulation on a single session."""
    n = len(mid_p)
    inventory = 0.0
    cash_bps = 0.0
    total_fees_bps = 0.0

    orders_placed = 0
    orders_filled = 0
    orders_partial = 0
    orders_cancelled = 0
    orders_unfilled = 0

    adverse_markouts_bps: list[float] = []
    realized_round_trips_bps: list[float] = []
    equity_curve_bps: list[float] = []

    # Active resting order state: None or dict
    active_order: dict[str, float | int] | None = None
    open_entries: list[tuple[int, float]] = []  # (side +1/-1, entry_price)

    def _record_fill(side: int, fill_price: float, qty: float, step_idx: int) -> None:
        nonlocal inventory, cash_bps, total_fees_bps
        ref_mid = mid_p[step_idx]
        fee_bps = cfg.cost_per_leg_bps * qty
        total_fees_bps += fee_bps

        # Cash flow normalized in bps of ref_mid
        cash_bps -= side * (fill_price / ref_mid) * 10000.0 * qty + fee_bps
        inventory += side * qty

        # Post-fill adverse selection markout at t + 5 (if within session)
        if step_idx + 5 < n and ref_mid > 0:
            fut_mid = mid_p[step_idx + 5]
            markout = side * ((fut_mid - fill_price) / fill_price) * 10000.0
            adverse_markouts_bps.append(float(markout))

        # FIFO round-trip PnL tracking for trade expectancy & PF
        if open_entries and open_entries[0][0] != side:
            e_side, e_price = open_entries.pop(0)
            gross_rt = e_side * ((fill_price - e_price) / e_price) * 10000.0
            realized_round_trips_bps.append(float(gross_rt - 2.0 * cfg.cost_per_leg_bps))
        else:
            open_entries.append((side, fill_price))

    for t in range(n):
        bp, ap = float(bid_p0[t]), float(ask_p0[t])
        bq, aq = float(bid_q0[t]), float(ask_q0[t])
        mp = float(mid_p[t])
        sig = float(pred_bps[t])

        if bp <= 0 or ap <= 0 or bp >= ap or mp <= 0:
            equity_curve_bps.append(cash_bps + inventory * 10000.0)
            continue

        # 1. Check resting passive order fill / cancel at step t (from t-1 or earlier)
        if active_order is not None and t > int(active_order["placed_t"]):
            side = int(active_order["side"])
            q_price = float(active_order["price"])
            age = t - int(active_order["placed_t"])

            # Adverse-flip cancellation (Strategies D & E)
            cancel_for_adv = (
                cfg.strategy in ("D_ADV_SHIELD", "E_ADAPTIVE")
                and ((side == 1 and sig < -cfg.adv_shield_bps) or (side == -1 and sig > cfg.adv_shield_bps))
            )
            cancel_for_ttl = (
                cfg.strategy in ("C_CANCEL", "D_ADV_SHIELD", "E_ADAPTIVE")
                and age >= cfg.cancel_steps
            ) or (age >= cfg.max_hold_steps)

            filled_qty = 0.0
            if side == 1:
                if ap <= q_price or bp < q_price:
                    filled_qty = 1.0
                elif bp == q_price:
                    q_drop = max(0.0, float(active_order["prev_depth"]) - bq)
                    active_order["queue_ahead"] = float(active_order["queue_ahead"]) - q_drop
                    active_order["prev_depth"] = bq
                    if float(active_order["queue_ahead"]) <= 0.0:
                        filled_qty = cfg.partial_fill_ratio
            else:
                if bp >= q_price or ap > q_price:
                    filled_qty = 1.0
                elif ap == q_price:
                    q_drop = max(0.0, float(active_order["prev_depth"]) - aq)
                    active_order["queue_ahead"] = float(active_order["queue_ahead"]) - q_drop
                    active_order["prev_depth"] = aq
                    if float(active_order["queue_ahead"]) <= 0.0:
                        filled_qty = cfg.partial_fill_ratio

            if filled_qty > 0.0:
                orders_filled += 1
                if filled_qty < 1.0:
                    orders_partial += 1
                _record_fill(side, q_price, filled_qty, t)
                active_order = None
            elif cancel_for_adv or cancel_for_ttl:
                orders_cancelled += 1
                orders_unfilled += 1
                active_order = None

        # 2. Place new order if flat of resting order
        if cfg.strategy == "A_MARKET":
            # Aggressive market order baseline (non-overlapping H=5)
            if t % cfg.max_hold_steps == 0 and abs(sig) > cfg.signal_thresh_bps:
                side = 1 if sig > 0 else -1
                if abs(inventory + side) <= cfg.max_inventory:
                    orders_placed += 1
                    orders_filled += 1
                    fill_p = ap if side == 1 else bp
                    _record_fill(side, fill_p, 1.0, t)
                    # Exit after max_hold_steps if within session
                    exit_t = min(n - 1, t + cfg.max_hold_steps)
                    exit_p = float(bid_p0[exit_t]) if side == 1 else float(ask_p0[exit_t])
                    if exit_p > 0:
                        orders_placed += 1
                        orders_filled += 1
                        _record_fill(-side, exit_p, 1.0, exit_t)

        elif active_order is None:
            # Determine desired quote side
            desired_side = 0
            if cfg.strategy in ("B_PASSIVE", "C_CANCEL", "D_ADV_SHIELD"):
                if sig > cfg.signal_thresh_bps:
                    desired_side = 1
                elif sig < -cfg.signal_thresh_bps:
                    desired_side = -1
            elif cfg.strategy == "E_ADAPTIVE":
                # Inventory-aware quoting: tighten/prioritize inventory-reducing side
                if inventory > 0 and sig < cfg.adv_shield_bps:
                    desired_side = -1
                elif inventory < 0 and sig > -cfg.adv_shield_bps:
                    desired_side = 1
                elif sig > cfg.signal_thresh_bps:
                    desired_side = 1
                elif sig < -cfg.signal_thresh_bps:
                    desired_side = -1

            if desired_side != 0 and abs(inventory + desired_side) <= cfg.max_inventory:
                offset = cfg.quote_offset_ticks * cfg.tick_size
                q_price = (bp - offset) if desired_side == 1 else (ap + offset)
                depth = bq if desired_side == 1 else aq
                orders_placed += 1
                active_order = {
                    "side": desired_side,
                    "price": q_price,
                    "placed_t": t,
                    "queue_ahead": cfg.queue_fraction * depth,
                    "prev_depth": depth,
                }

        # Mark-to-market equity in bps
        mtm_bps = cash_bps + inventory * (mp / mp) * 10000.0
        # Better MTM: track cumulative realized + unrealized vs entry
        equity_curve_bps.append(float(sum(realized_round_trips_bps)))

    # Close any remaining open inventory at final mid-price (paying 1 leg fee + half spread)
    if abs(inventory) > 1e-9 and mid_p[-1] > 0:
        last_side = -1 if inventory > 0 else 1
        liq_p = float(bid_p0[-1]) if last_side == -1 else float(ask_p0[-1])
        if liq_p > 0:
            _record_fill(last_side, liq_p, abs(inventory), n - 1)

    if active_order is not None:
        orders_unfilled += 1

    rt_arr = np.asarray(realized_round_trips_bps, dtype=np.float64)
    n_rt = len(rt_arr)
    net_pnl = float(np.sum(rt_arr)) if n_rt > 0 else 0.0
    avg_exp = float(np.mean(rt_arr)) if n_rt > 0 else 0.0
    win_rate = float(np.mean(rt_arr > 0.0)) if n_rt > 0 else 0.0

    wins = rt_arr[rt_arr > 0.0]
    losses = rt_arr[rt_arr < 0.0]
    pf = float(np.sum(wins) / abs(np.sum(losses))) if len(losses) > 0 and np.sum(losses) != 0 else (99.9 if len(wins) > 0 else 0.0)

    if n_rt > 1:
        eq = np.cumsum(rt_arr)
        pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        max_dd = float(np.min(eq - pk))
        std = float(np.std(rt_arr, ddof=1))
        d_std = float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0
        sharpe = float((avg_exp / std) * np.sqrt(n_rt)) if std > 1e-12 else 0.0
        sortino = float((avg_exp / d_std) * np.sqrt(n_rt)) if d_std > 1e-12 else 0.0
    else:
        max_dd, sharpe, sortino = 0.0, 0.0, 0.0

    return {
        "orders_placed": int(orders_placed),
        "orders_filled": int(orders_filled),
        "orders_partial": int(orders_partial),
        "orders_cancelled": int(orders_cancelled),
        "orders_unfilled": int(orders_unfilled),
        "fill_rate": float(orders_filled / max(1, orders_placed)),
        "round_trips": int(n_rt),
        "net_pnl_bps": net_pnl,
        "avg_expectancy_bps": avg_exp,
        "win_rate": win_rate,
        "profit_factor": pf,
        "max_dd_bps": max_dd,
        "sharpe": sharpe,
        "sortino": sortino,
        "total_fees_bps": float(total_fees_bps),
        "mean_adverse_markout_bps": float(np.mean(adverse_markouts_bps)) if adverse_markouts_bps else 0.0,
    }
