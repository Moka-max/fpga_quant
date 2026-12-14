# Phase 4A: Python–FPGA Integration Report

**Status:** **PASSED (`0` Python–Verilog Mismatches across `212` Streamed Vectors)**  
**Execution Mode:** RTL Simulation via `Icarus Verilog 14.0` (`iverilog` + `vvp`) — *no physical FPGA execution claimed.*

---

## 1. Delivered Modules (`fpga_quant_project/python/`)
1. [market_data_adapter.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/market_data_adapter.py) — Reads Phase 1/2 `OrderBookSnapshot` records via `DeterministicMarketReplayer` (or deterministic validation dataset), converts prices to integer paise (`× 100`) and 5-level quantities to `uint32`, preserves original `exchange_time_ns` / `receive_time_ns` / `sequence_id`, and flags (never discards) zero-volume, crossed, locked, or invalid cycles.
2. [fpga_interface.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/fpga_interface.py) — Deterministic `iverilog -g2001` + `vvp` runner over [feature_engine.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/feature_engine.v) and [tb_feature_stream.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/tb_feature_stream.v), capturing compile/sim logs, exit codes, and record-count errors.
3. [feature_collector.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/feature_collector.py) — Parses 35-cycle-aligned RTL outputs, restores exact timestamps, preserves integer `Q2.16` / paise values alongside decoded floats, and verifies 1:1 equality against independent Python fixed-point references.
4. [feature_dataset.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/feature_dataset.py) — Persists the synchronized feature dataset to Apache Parquet ([fpga_features.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features.parquet)) using an explicit 32-column `pyarrow` schema.

---

## 2. Reproducible Execution Command
```powershell
.venv\Scripts\python fpga_quant_project\python\feature_dataset.py --num-snapshots 200 --window-k 5 --interleave-invalid 25
```
*(To run against a recorded Phase 1/2 L2 Parquet session: pass `--data-root <path> --session <date_or_session>`.)*

---

## 3. Integration Test Results (`212` Streamed Vectors)
| Check | Result |
|---|---|
| Input Vectors (`valid_in=1` + interleaved `valid_in=0`) | `212` (`204` valid + `8` invalid cycles) |
| Synchronized FPGA Output Rows | `212` (1:1 match, 35-cycle latency accounted) |
| Python-vs-Verilog Bit Mismatches | **`0`** |
| Zero-Volume Books Handled | `1` (`mid_price` & `spread` valid; `obi`/`wobi`/`microprice` error flagged) |
| Crossed / Locked Books Handled | `2` (`obi`/`wobi` valid; `mid`/`spread`/`microprice` error flagged; momentum held) |
| Momentum Warmup Cycles (`k=5`) | `5` (`momentum_warmup_pending = True`, then exact `M_t` output) |
| Parquet Output Shape | `(212, 32)` at [fpga_features.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features.parquet) |

---

## 4. Known Limitations
1. **RTL Simulation Only:** Executed via `Icarus Verilog 14.0` (`iverilog` + `vvp`), not physical FPGA hardware.
2. **Recorded L2 Book Availability:** `hft/data/normalized/` currently contains trade Parquet files (`nse_options_trade_001/002`), so this validation used `build_validation_snapshots()`; when live 5-level `OrderBookSnapshot` Parquet sessions are recorded under `HFT-DATA-RECORDER-002`, pass `--data-root` and `--session` directly.
3. **Fixed-Point Price Scale:** Prices are quantized to integer paise (`× 100`, exact for `₹0.05` NSE ticks) in `uint32` (max `₹42,949,672.95`).
