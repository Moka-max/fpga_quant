"""
Phase 4A: Synchronized FPGA Feature Dataset Builder & Parquet Storage.

Orchestrates the full Phase 4A pipeline:
  market_data_adapter -> fpga_interface (iverilog/vvp) -> feature_collector -> Parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pyarrow as pa
import pyarrow.parquet as pq

from feature_collector import CollectionReport, collect_and_validate_features
from fpga_interface import SimulationRunResult, run_feature_engine_sim
from market_data_adapter import (
    build_validation_snapshots,
    load_replay_snapshots,
    snapshots_to_rtl_vectors,
)

FPGA_FEATURE_ARROW_SCHEMA = pa.schema([
    ("snapshot_index", pa.int64()),
    ("exchange_time_ns", pa.int64()),
    ("receive_time_ns", pa.int64()),
    ("sequence_id", pa.int64()),
    ("symbol", pa.string()),
    ("source_note", pa.string()),
    ("feature_valid", pa.bool_()),
    ("obi_q2_16", pa.int32()),
    ("wobi_q2_16", pa.int32()),
    ("mid_paise", pa.int64()),
    ("spread_paise", pa.int64()),
    ("microprice_paise", pa.int64()),
    ("momentum_paise", pa.int64()),
    ("obi", pa.float64()),
    ("wobi", pa.float64()),
    ("mid_price", pa.float64()),
    ("spread", pa.float64()),
    ("microprice", pa.float64()),
    ("momentum", pa.float64()),
    ("obi_valid", pa.bool_()),
    ("obi_zero_vol_err", pa.bool_()),
    ("wobi_valid", pa.bool_()),
    ("wobi_zero_vol_err", pa.bool_()),
    ("mid_valid", pa.bool_()),
    ("mid_invalid_err", pa.bool_()),
    ("spread_valid", pa.bool_()),
    ("spread_invalid_err", pa.bool_()),
    ("microprice_valid", pa.bool_()),
    ("microprice_invalid_err", pa.bool_()),
    ("momentum_valid", pa.bool_()),
    ("momentum_warmup_pending", pa.bool_()),
    ("momentum_window_err", pa.bool_()),
])


def build_and_save_feature_dataset(
    project_root: Path,
    data_root: Optional[Path] = None,
    session_or_date: Optional[str] = None,
    symbols: Optional[list[str]] = None,
    num_snapshots: int = 200,
    window_k: int = 5,
    interleave_invalid_every: int = 25,
    out_parquet: Optional[Path] = None,
) -> tuple[SimulationRunResult, CollectionReport, Path]:
    """Run end-to-end Phase 4A pipeline and persist synchronized Parquet dataset."""
    if data_root is not None and session_or_date is not None:
        snapshots = load_replay_snapshots(data_root=data_root, session_or_date=session_or_date, symbols=symbols)
        if not snapshots:
            raise RuntimeError(f"No BOOK snapshots found in {data_root} for '{session_or_date}'.")
    else:
        snapshots = build_validation_snapshots(num_normal=num_snapshots)

    vectors = snapshots_to_rtl_vectors(
        snapshots=snapshots,
        weights=(5, 4, 3, 2, 1),
        window_k=window_k,
        interleave_invalid_every=interleave_invalid_every,
    )

    sim_res = run_feature_engine_sim(project_root=project_root, vectors=vectors)
    if not sim_res.success:
        raise RuntimeError(f"FPGA RTL simulation failed: {sim_res.error_message}\n{sim_res.compile_stderr}\n{sim_res.sim_stderr}")

    df, report = collect_and_validate_features(vectors=vectors, stream_out_path=sim_res.stream_out_path)
    if report.mismatches != 0:
        raise AssertionError(f"Python-vs-FPGA mismatches: {report.mismatches} -> {report.mismatch_details}")

    target = out_parquet or (project_root / "sim" / "fpga_features.parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=FPGA_FEATURE_ARROW_SCHEMA, preserve_index=False)
    pq.write_table(table, target, compression="snappy")
    return sim_res, report, target


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4A: Build FPGA-generated Parquet feature dataset.")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional Phase 1/2 data root for DeterministicMarketReplayer.")
    parser.add_argument("--session", type=str, default=None, help="Session/date string for DeterministicMarketReplayer.")
    parser.add_argument("--symbol", type=str, default=None, help="Optional symbol filter for DeterministicMarketReplayer.")
    parser.add_argument("--num-snapshots", type=int, default=200, help="Normal snapshots in validation dataset.")
    parser.add_argument("--window-k", type=int, default=5, help="Momentum lookback window k.")
    parser.add_argument("--interleave-invalid", type=int, default=25, help="Insert invalid cycle every N snapshots (0=off).")
    parser.add_argument("--out", type=Path, default=None, help="Output Parquet path.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sim_res, report, out_path = build_and_save_feature_dataset(
        project_root=project_root,
        data_root=args.data_root,
        session_or_date=args.session,
        symbols=[args.symbol] if args.symbol else None,
        num_snapshots=args.num_snapshots,
        window_k=args.window_k,
        interleave_invalid_every=args.interleave_invalid,
        out_parquet=args.out,
    )

    print("=== PHASE 4A INTEGRATION REPORT ===")
    print(f"Input vectors           : {report.input_count}")
    print(f"Output rows             : {report.output_count}")
    print(f"Python-Verilog mismatch : {report.mismatches}")
    print(f"Invalid cycles (valid=0): {report.invalid_cycles}")
    print(f"Zero-volume books       : {report.zero_volume_count}")
    print(f"Crossed/locked books    : {report.crossed_or_locked_count}")
    print(f"Momentum warmup cycles  : {report.warmup_cycles}")
    print(f"Parquet output          : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
