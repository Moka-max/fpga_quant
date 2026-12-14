"""
Phase 4A: Feature Collector & Reference Validator.

Parses synchronized 35-cycle-aligned RTL outputs from `stream_out.txt`,
matches every output back to its original market-data timestamp and sequence_id,
preserves integer fixed-point precision and signedness, and validates 1:1
equality against independent Python fixed-point reference calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from market_data_adapter import PRICE_SCALE, RTLInputVector
from obi_reference import Q_ONE, compute_obi_fixed
from wobi_reference import compute_wobi_fixed
from price_spread_reference import compute_midprice_fixed, compute_spread_fixed
from microprice_reference import compute_microprice_fixed
from momentum_reference import MomentumReference


@dataclass(frozen=True)
class CollectionReport:
    input_count: int
    output_count: int
    mismatches: int
    invalid_cycles: int
    crossed_or_locked_count: int
    zero_volume_count: int
    warmup_cycles: int
    mismatch_details: list[str]


def collect_and_validate_features(
    vectors: Sequence[RTLInputVector],
    stream_out_path: Path,
) -> tuple[pd.DataFrame, CollectionReport]:
    """Parse FPGA outputs, align timestamps, and verify against Python reference."""
    raw_lines = [ln.strip() for ln in stream_out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(raw_lines) != len(vectors):
        raise RuntimeError(
            f"Timestamp alignment error: {len(vectors)} input vectors vs {len(raw_lines)} FPGA output rows."
        )

    mom_ref = MomentumReference(max_window=64)
    records: list[dict] = []
    mismatches = 0
    mismatch_details: list[str] = []
    invalid_cycles = 0
    crossed_or_locked = 0
    zero_vol = 0
    warmup_cycles = 0

    for vec, ln in zip(vectors, raw_lines):
        cols = [int(x) for x in ln.split()]
        if len(cols) != 20:
            raise ValueError(f"Expected 20 columns in stream_out.txt at index {vec.index}, got {len(cols)}.")

        (
            fv,
            obi_q, obi_v, obi_e,
            wobi_q, wobi_v, wobi_e,
            mid_paise, mid_v, mid_e,
            sp_paise, sp_v, sp_e,
            mp_paise, mp_v, mp_e,
            mom_paise, mom_v, mom_wp, mom_we,
        ) = cols

        if not vec.valid_in:
            invalid_cycles += 1
            exp = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, *mom_ref.step(0, 0, vec.window_k))
        else:
            r_obi = compute_obi_fixed(vec.bid_qtys, vec.ask_qtys)
            r_wobi = compute_wobi_fixed(vec.bid_qtys, vec.ask_qtys, vec.weights)
            m_o, m_v, m_e = compute_midprice_fixed(vec.bid_price_0, vec.ask_price_0)
            s_o, s_v, s_e = compute_spread_fixed(vec.bid_price_0, vec.ask_price_0)
            mp_o, mp_v_ref, mp_e_ref = compute_microprice_fixed(
                vec.bid_price_0, vec.ask_price_0, vec.bid_qtys[0], vec.ask_qtys[0]
            )
            mom_o, mom_v_ref, mom_wp_ref, mom_we_ref = mom_ref.step(m_v, m_o, vec.window_k)
            exp = (
                1,
                r_obi.obi_q2_16, r_obi.valid_out, r_obi.zero_vol_err,
                r_wobi.wobi_q2_16, r_wobi.valid_out, r_wobi.zero_vol_err,
                m_o, m_v, m_e,
                s_o, s_v, s_e,
                mp_o, mp_v_ref, mp_e_ref,
                mom_o, mom_v_ref, mom_wp_ref, mom_we_ref,
            )

        if tuple(cols) != exp:
            mismatches += 1
            if len(mismatch_details) < 10:
                mismatch_details.append(f"idx={vec.index} got={tuple(cols)} exp={exp}")

        if obi_e:
            zero_vol += 1
        if mid_e:
            crossed_or_locked += 1
        if mom_wp:
            warmup_cycles += 1

        records.append({
            "snapshot_index": vec.index,
            "exchange_time_ns": vec.exchange_time_ns,
            "receive_time_ns": vec.receive_time_ns,
            "sequence_id": vec.sequence_id,
            "symbol": vec.symbol,
            "source_note": vec.source_note,
            "feature_valid": bool(fv),
            "obi_q2_16": obi_q,
            "wobi_q2_16": wobi_q,
            "mid_paise": mid_paise,
            "spread_paise": sp_paise,
            "microprice_paise": mp_paise,
            "momentum_paise": mom_paise,
            "obi": obi_q / Q_ONE,
            "wobi": wobi_q / Q_ONE,
            "mid_price": mid_paise / PRICE_SCALE,
            "spread": sp_paise / PRICE_SCALE,
            "microprice": mp_paise / PRICE_SCALE,
            "momentum": mom_paise / PRICE_SCALE,
            "obi_valid": bool(obi_v),
            "obi_zero_vol_err": bool(obi_e),
            "wobi_valid": bool(wobi_v),
            "wobi_zero_vol_err": bool(wobi_e),
            "mid_valid": bool(mid_v),
            "mid_invalid_err": bool(mid_e),
            "spread_valid": bool(sp_v),
            "spread_invalid_err": bool(sp_e),
            "microprice_valid": bool(mp_v),
            "microprice_invalid_err": bool(mp_e),
            "momentum_valid": bool(mom_v),
            "momentum_warmup_pending": bool(mom_wp),
            "momentum_window_err": bool(mom_we),
        })

    df = pd.DataFrame(records)
    report = CollectionReport(
        input_count=len(vectors),
        output_count=len(df),
        mismatches=mismatches,
        invalid_cycles=invalid_cycles,
        crossed_or_locked_count=crossed_or_locked,
        zero_volume_count=zero_vol,
        warmup_cycles=warmup_cycles,
        mismatch_details=mismatch_details,
    )
    return df, report
