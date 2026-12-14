# Phase 5A & 5B Verification Report — Signal Generator & Risk Manager

**Target FPGA:** Tang Nano 20K (`Gowin GW2AR-18`, 27 MHz initial clock, Verilog-2001)  
**Arithmetic Format:** Signed 16-bit Q8.8 fixed-point (`model_prediction`, `entry_threshold`, `signal_confidence`, `min_confidence`)  
**Status:** RTL Simulation & Python Bit-Exact Verification **PASSED** | Yosys Gowin Synthesis **PASSED**

---

## 1. Delivered Files

| Component | Path | Purpose |
|---|---|---|
| Phase 5A RTL | `fpga_quant_project/rtl/signal_generator.v` | 1-cycle registered directional signal generator with confidence, horizon, and explicit expiry |
| Phase 5B RTL | `fpga_quant_project/rtl/risk_manager.v` | 1-cycle registered independent risk manager with final authority over signal gating & kill-switch |
| Phase 5A Python Ref | `fpga_quant_project/python/signal_generator_reference.py` | Bit-exact Q8.8 Python reference (`SignalGeneratorReference`) |
| Phase 5B Python Ref | `fpga_quant_project/python/risk_manager_reference.py` | Bit-exact Python reference (`RiskManagerReference`) |
| Phase 5A Testbench | `fpga_quant_project/testbenches/tb_signal_generator.v` | Self-checking Verilog-2001 testbench (`sim/signal_generator.vcd`) |
| Phase 5B Testbench | `fpga_quant_project/testbenches/tb_risk_manager.v` | Self-checking Verilog-2001 testbench (`sim/risk_manager.vcd`) |
| Pytest Suite | `fpga_quant_project/tests/test_phase5.py` | Generates deterministic test vectors, runs `iverilog`/`vvp`, and verifies 100% RTL-vs-Python match |

---

## 2. Module Specifications

### 2.1 `signal_generator.v` (Phase 5A)
- **Latency / Throughput:** 1 clock cycle (registered outputs), 1 decision/cycle.
- **Reset:** Synchronous active-high (`rst`).
- **Direction Encoding (`signal_direction`):** `2'b00` = NEUTRAL/HOLD, `2'b01` = BUY (`+1`), `2'b10` = SELL (`-1`).
- **Core Logic:**
  - Uses 17-bit signed magnitude calculation (`{pred[15], pred}`) so `-32768` (`0x8000`) negates without 16-bit overflow.
  - Emits `BUY`/`SELL` only when `enable == 1`, `feature_valid == 1`, `entry_threshold > 0`, `min_confidence >= 0`, `holding_horizon > 0`, `signal_confidence >= min_confidence`, and `|model_prediction| >= entry_threshold`.
  - Sets `signal_valid = 1` whenever `enable && feature_valid` (unless invalid config/inputs), and sets `signal_expiry = holding_horizon` on active directional signals (`0` otherwise).

### 2.2 `risk_manager.v` (Phase 5B)
- **Latency / Throughput:** 1 clock cycle (registered outputs), 1 risk decision/cycle.
- **Reset:** Synchronous active-high (`rst`); clears latched `kill_switch_latched`.
- **Independent Final Authority:** Evaluates `signal_valid`, `signal_direction`, `order_qty`, `current_inventory`, `total_pnl`, and risk limits independently of `signal_generator`.
- **Checks & Status Codes (`risk_status`):**
  - `0`: Approved / Pass-through (`approved_signal`, `approved_valid`)
  - `1`: `emergency_stop` or latched `kill_switch` active
  - `2`: Invalid input (`order_qty == 0`, `max_order_qty == 0`, `max_abs_inventory < 0`, `signal_direction == 2'b11`, or `signal_valid == 0`)
  - `3`: Order quantity limit exceeded (`order_qty > max_order_qty`)
  - `4`: Inventory limit exceeded (`|next_inventory| > max_abs_inventory`, computed in 17-bit signed arithmetic)
  - `5`: Daily loss limit breached (`total_pnl <= min_pnl_limit` in 33-bit signed arithmetic; latches `kill_switch` until `rst`)
  - `6`: Neutral signal (`signal_direction == 2'b00`)

---

## 3. Simulation & Bit-Exact Verification Results

Executed via `.venv/Scripts/pytest fpga_quant_project/tests/test_phase5.py -v -s` using Icarus Verilog (`iverilog -g2001` / `vvp`):

| Test Suite | Vector Count | Passed | Failed | VCD Waveform |
|---|---:|---:|---:|---|
| `test_signal_generator_rtl_matches_python` | 162 | 162 | 0 | `fpga_quant_project/sim/signal_generator.vcd` |
| `test_risk_manager_rtl_matches_python` | 163 | 163 | 0 | `fpga_quant_project/sim/risk_manager.vcd` |
| **Total (`pytest`)** | **325** | **325** | **0** | **`2 passed in 0.35s`** |

Coverage includes synchronous reset, `enable=0`, `feature_valid=0`, Q8.8 extreme boundaries (`-32768`, `+32767`), exact threshold & confidence boundaries, neutral/BUY/SELL transitions, order-qty limits, signed inventory long/short exposure limits, 33-bit PnL loss-limit breach + kill-switch latching & reset recovery, `emergency_stop`, and invalid `signal_direction` (`2'b11`).

---

## 4. Yosys Gowin Synthesis (`synth_gowin`, Yosys 0.71+211)

Both modules synthesized cleanly with **0 inferred latches**:

| Resource / Metric | `signal_generator` | `risk_manager` |
|---|---:|---:|
| Total Cells | 800 | 610 |
| Flip-Flops (`DFFR` / `DFFRE`) | 36 (`2 DFFR + 34 DFFRE`) | 23 (`22 DFFR + 1 DFFRE`) |
| `ALU` | 81 | 149 |
| `LUT1` / `LUT2` / `LUT3` / `LUT4` | 195 / 9 / 18 / 105 (327 total) | 36 / 9 / 31 / 106 (182 total) |
| `MUX2_LUT5` / `6` / `7` / `8` | 135 / 66 / 33 / 16 (250 total) | 47 / 11 / 4 / 1 (63 total) |
| `IBUF` / `OBUF` | 84 / 20 | 167 / 24 |
| `GND` / `VCC` | 1 / 1 | 1 / 1 |
