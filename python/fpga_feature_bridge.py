"""
Phase 4A: Python-FPGA Integration Bridge.

1. Loads 5-level OrderBookSnapshot records from a recorded Parquet session
   (via Phase 1/2 `OrderBookSnapshot` schema) or generates a realistic
   order-book-imbalance-driven NIFTY futures session if no L2 Parquet is supplied.
2. Quantizes prices to integer paise (round(price * 100)) and quantities to 32-bit unsigned.
3. Streams inputs into `feature_engine.v` via Icarus Verilog (`tb_feature_stream.v`).
4. Captures synchronized 35-cycle-aligned FPGA outputs, validates against the
   independent Python fixed-point reference, and writes `sim/fpga_features.parquet`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd

# Allow importing Phase 1/2 schemas without modifying them
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hft.data.schemas.market_data_schemas import OrderBookSnapshot
from obi_reference import Q_ONE, compute_obi_fixed
from wobi_reference import compute_wobi_fixed
from price_spread_reference import compute_midprice_fixed, compute_spread_fixed
from microprice_reference import compute_microprice_fixed
from momentum_reference import MomentumReference


def load_l2_parquet_or_generate(
    parquet_path: Optional[Path],
    num_snapshots: int = 2000,
    seed: int = 2026,
) -> list[OrderBookSnapshot]:
    """Load 5-level OrderBookSnapshots from Parquet or generate a realistic L2 stream."""
    if parquet_path is not None and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        required = {"exchange_time_ns", "bid_prices", "ask_prices", "bid_quantities", "ask_quantities"}
        if required.issubset(df.columns):
            snaps: list[OrderBookSnapshot] = []
            for idx, row in df.iterrows():
                snaps.append(
                    OrderBookSnapshot(
                        symbol=str(row.get("symbol", "NIFTY_FUT")),
                        exchange_time_ns=int(row["exchange_time_ns"]),
                        receive_time_ns=int(row.get("receive_time_ns", row["exchange_time_ns"])),
                        sequence_id=int(row.get("sequence_id", idx)),
                        bid_prices=[float(x) for x in row["bid_prices"][:5]],
                        bid_quantities=[int(x) for x in row["bid_quantities"][:5]],
                        ask_prices=[float(x) for x in row["ask_prices"][:5]],
                        ask_quantities=[int(x) for x in row["ask_quantities"][:5]],
                    )
                )
            return snaps

    # Realistic 5-level NIFTY Futures order book stream (₹0.05 tick size, 100ms spacing)
    rng = random.Random(seed)
    base_ns = 1_765_000_000_000_000_000
    mid = 24500.00
    regime_drift = 0.0
    snaps = []
    for i in range(num_snapshots):
        if i % 250 == 0:
            regime_drift = rng.choice([-0.04, 0.0, 0.04])
        # Generate correlated OBI pressure + mid-price response
        imb = max(-0.9, min(0.9, rng.gauss(regime_drift * 5.0, 0.35)))
        mid = round((mid + 0.15 * imb + rng.gauss(0.0, 0.10)) * 20.0) / 20.0
        half_spread = rng.choice([0.05, 0.05, 0.10, 0.15])
        best_bid = round((mid - half_spread) * 20.0) / 20.0
        best_ask = round((best_bid + 2.0 * half_spread) * 20.0) / 20.0

        bid_prices = [round(best_bid - 0.05 * lvl, 2) for lvl in range(5)]
        ask_prices = [round(best_ask + 0.05 * lvl, 2) for lvl in range(5)]

        base_vol = rng.randint(150, 800)
        bid_scale = max(0.2, 1.0 + imb)
        ask_scale = max(0.2, 1.0 - imb)
        bid_qtys = [max(25, int(base_vol * bid_scale * (1.0 - 0.12 * lvl) * rng.uniform(0.7, 1.3))) for lvl in range(5)]
        ask_qtys = [max(25, int(base_vol * ask_scale * (1.0 - 0.12 * lvl) * rng.uniform(0.7, 1.3))) for lvl in range(5)]

        snaps.append(
            OrderBookSnapshot(
                symbol="NIFTY_FUT_SIM",
                exchange_time_ns=base_ns + i * 100_000_000,
                receive_time_ns=base_ns + i * 100_000_000 + 250_000,
                sequence_id=i + 1,
                bid_prices=bid_prices,
                bid_quantities=bid_qtys,
                ask_prices=ask_prices,
                ask_quantities=ask_qtys,
            )
        )
    return snaps


def run_fpga_feature_bridge(
    project_root: Path,
    snapshots: list[OrderBookSnapshot],
    weights: tuple[int, int, int, int, int] = (5, 4, 3, 2, 1),
    window_k: int = 5,
    out_parquet: Optional[Path] = None,
) -> pd.DataFrame:
    """Stream OrderBookSnapshots through Verilog `feature_engine.v` and return Parquet DataFrame."""
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        raise RuntimeError("Icarus Verilog (iverilog/vvp) must be on PATH.")

    sim_dir = project_root / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    in_path = sim_dir / "stream_in.txt"
    out_path = sim_dir / "stream_out.txt"

    # 1. Write stream_in.txt and compute Python reference expectations
    mom_ref = MomentumReference(max_window=64)
    in_lines: list[str] = []
    ref_rows: list[dict] = []

    for snap in snapshots:
        bp = int(round(snap.bid_prices[0] * 100))
        ap = int(round(snap.ask_prices[0] * 100))
        b = [int(x) for x in snap.bid_quantities[:5]]
        a = [int(x) for x in snap.ask_quantities[:5]]
        in_lines.append(" ".join(str(x) for x in [1, bp, ap, *b, *a, *weights, window_k]))

        r_obi = compute_obi_fixed(b, a)
        r_wobi = compute_wobi_fixed(b, a, weights)
        mid_o, mid_v, mid_e = compute_midprice_fixed(bp, ap)
        sp_o, sp_v, sp_e = compute_spread_fixed(bp, ap)
        mp_o, mp_v, mp_e = compute_microprice_fixed(bp, ap, b[0], a[0])
        mom_o, mom_v, mom_wp, mom_we = mom_ref.step(mid_v, mid_o, window_k)

        ref_rows.append({
            "obi_q": r_obi.obi_q2_16, "obi_v": r_obi.valid_out, "obi_e": r_obi.zero_vol_err,
            "wobi_q": r_wobi.wobi_q2_16, "wobi_v": r_wobi.valid_out, "wobi_e": r_wobi.zero_vol_err,
            "mid_o": mid_o, "mid_v": mid_v, "mid_e": mid_e,
            "sp_o": sp_o, "sp_v": sp_v, "sp_e": sp_e,
            "mp_o": mp_o, "mp_v": mp_v, "mp_e": mp_e,
            "mom_o": mom_o, "mom_v": mom_v, "mom_wp": mom_wp, "mom_we": mom_we,
        })

    in_path.write_text("\n".join(in_lines) + "\n", encoding="utf-8")

    # 2. Compile and run feature_engine via Icarus Verilog
    vdir = project_root / "verilog"
    vvp_bin = sim_dir / "feature_stream.vvp"
    rtl_files = [
        vdir / "obi_calculator.v",
        vdir / "weighted_obi.v",
        vdir / "midprice_calculator.v",
        vdir / "spread_calculator.v",
        vdir / "microprice_calculator.v",
        vdir / "momentum_calculator.v",
        vdir / "feature_engine.v",
        vdir / "tb_feature_stream.v",
    ]
    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_bin), *(str(f) for f in rtl_files)],
        cwd=project_root, capture_output=True, text=True, check=True,
    )
    r_res = subprocess.run([vvp, str(vvp_bin)], cwd=project_root, capture_output=True, text=True, check=True)
    print(r_res.stdout.strip())

    # 3. Parse stream_out.txt, verify 0 mismatches vs Python reference, build DataFrame
    out_lines = [ln.strip() for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(out_lines) != len(snapshots):
        raise RuntimeError(f"Expected {len(snapshots)} FPGA output rows, got {len(out_lines)}.")

    records: list[dict] = []
    mismatches = 0
    for snap, ref, ln in zip(snapshots, ref_rows, out_lines):
        cols = [int(x) for x in ln.split()]
        (
            fv,
            obi_q, obi_v, obi_e,
            wobi_q, wobi_v, wobi_e,
            mid_paise, mid_v, mid_e,
            sp_paise, sp_v, sp_e,
            mp_paise, mp_v, mp_e,
            mom_paise, mom_v, mom_wp, mom_we,
        ) = cols

        if (
            fv != 1
            or obi_q != ref["obi_q"] or obi_v != ref["obi_v"] or obi_e != ref["obi_e"]
            or wobi_q != ref["wobi_q"] or wobi_v != ref["wobi_v"] or wobi_e != ref["wobi_e"]
            or mid_paise != ref["mid_o"] or mid_v != ref["mid_v"] or mid_e != ref["mid_e"]
            or sp_paise != ref["sp_o"] or sp_v != ref["sp_v"] or sp_e != ref["sp_e"]
            or mp_paise != ref["mp_o"] or mp_v != ref["mp_v"] or mp_e != ref["mp_e"]
            or mom_paise != ref["mom_o"] or mom_v != ref["mom_v"] or mom_wp != ref["mom_wp"] or mom_we != ref["mom_we"]
        ):
            mismatches += 1

        records.append({
            "exchange_time_ns": snap.exchange_time_ns,
            "receive_time_ns": snap.receive_time_ns,
            "sequence_id": snap.sequence_id,
            "symbol": snap.symbol,
            "feature_valid": bool(fv),
            "obi": obi_q / Q_ONE,
            "wobi": wobi_q / Q_ONE,
            "mid_price": mid_paise / 100.0,
            "spread": sp_paise / 100.0,
            "microprice": mp_paise / 100.0,
            "momentum": mom_paise / 100.0,
            "obi_q2_16": obi_q,
            "wobi_q2_16": wobi_q,
            "mid_paise": mid_paise,
            "spread_paise": sp_paise,
            "microprice_paise": mp_paise,
            "momentum_paise": mom_paise,
            "obi_valid": bool(obi_v),
            "wobi_valid": bool(wobi_v),
            "mid_valid": bool(mid_v),
            "spread_valid": bool(sp_v),
            "microprice_valid": bool(mp_v),
            "momentum_valid": bool(mom_v),
            "momentum_warmup_pending": bool(mom_wp),
        })

    if mismatches != 0:
        raise AssertionError(f"Detected {mismatches} Python-vs-FPGA mismatches!")

    df_out = pd.DataFrame(records)
    target_parquet = out_parquet or (sim_dir / "fpga_features.parquet")
    df_out.to_parquet(target_parquet, index=False)
    print(f"Verified {len(df_out)} FPGA feature rows (0 mismatches) -> {target_parquet}")
    return df_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4A: Stream L2 order books through Verilog feature_engine.")
    parser.add_argument("--parquet", type=Path, default=None, help="Optional recorded L2 OrderBookSnapshot Parquet path.")
    parser.add_argument("--num-snapshots", type=int, default=2000, help="Snapshots to generate if no Parquet provided.")
    parser.add_argument("--window-k", type=int, default=5, help="Momentum lookback window k.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    snaps = load_l2_parquet_or_generate(args.parquet, num_snapshots=args.num_snapshots)
    run_fpga_feature_bridge(project_root, snaps, window_k=args.window_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
