# Five-Level FPGA Order Book Imbalance (`obi_calculator`) Specification

**Status:** RTL & Python Reference Implemented | **RTL Simulation:** **PASSED (`70 PASSED, 0 FAILED`)** (`Icarus Verilog 14.0`)

---

## 1. Module Overview
`obi_calculator` ([obi_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/obi_calculator.v)) is a synthesizable Verilog-2001, 20-stage pipelined hardware engine that computes the five-level Order Book Imbalance:

$$\text{OBI} = \frac{\sum_{i=0}^{4} \text{bid\_qty}_i - \sum_{i=0}^{4} \text{ask\_qty}_i}{\sum_{i=0}^{4} \text{bid\_qty}_i + \sum_{i=0}^{4} \text{ask\_qty}_i}$$

- **Latency:** `20` clock cycles (fixed, deterministic)
- **Throughput:** `1` OBI update per clock cycle (supports back-to-back `valid_in = 1`)
- **Reset:** Synchronous active-high (`rst`)

---

## 2. Port Interface

| Port | Direction | Width / Type | Description |
|---|---|---|---|
| `clk` | `input` | 1-bit | System clock (rising-edge triggered) |
| `rst` | `input` | 1-bit | Synchronous active-high reset |
| `valid_in` | `input` | 1-bit | Input data valid strobe |
| `bid_qty_0..4` | `input` | `32-bit unsigned` (`[31:0]`) | Level 1–5 bid quantities |
| `ask_qty_0..4` | `input` | `32-bit unsigned` (`[31:0]`) | Level 1–5 ask quantities |
| `obi_out` | `output` | `18-bit signed Q2.16` (`signed [17:0]`) | Signed OBI in `[-1.0, +1.0]` |
| `valid_out` | `output` | 1-bit | High when `obi_out` is valid (`0` on zero-volume or invalid input) |
| `zero_vol_err` | `output` | 1-bit | High when `valid_in = 1` had `total_bid + total_ask == 0` |

---

## 3. Arithmetic Widths & Fixed-Point Format

| Signal | Width | Type | Max Value / Range | Overflow Proof |
|---|---|---|---|---|
| `bid_qty_0..4`, `ask_qty_0..4` | 32-bit | Unsigned | $2^{32} - 1 = 4,294,967,295$ | Input bound |
| `bid_total_s1`, `ask_total_s1` | 35-bit | Unsigned | $5 \times (2^{32}-1) = 21,474,836,475$ | $< 2^{35} = 34,359,738,368$ |
| `denom_s2` | 36-bit | Unsigned | $10 \times (2^{32}-1) = 42,949,672,950$ | $< 2^{36} = 68,719,476,736$ |
| `rem_s2`, `div_rem[0..16]` | 36-bit | Unsigned | $0 \le \text{rem} < \text{denom}$ | Strictly bounded by `denom` |
| `div_quot[0..16]` | 17-bit | Unsigned `Q1.16` | $[0, 65536]$ ($0.0$ to $1.0$) | $|\text{OBI}| \le 1.0$ |
| `obi_out` | 18-bit | Signed `Q2.16` | $[-65536, +65536]$ ($-1.0$ to $+1.0$) | Clamped before sign application |

### Q2.16 Encoding & Rounding
- **Encoding:** `1` sign bit + `1` integer bit + `16` fractional bits (`1 LSB = 2^-16 ≈ 1.5259e-5`).
  - `+1.0` $\rightarrow$ `18'sd65536` (`18'h10000`)
  - `-1.0` $\rightarrow$ `-18'sd65536` (`18'h30000`)
- **Rounding:** Round-half-away-from-zero using the final divider remainder (`2 * rem >= denom` $\equiv$ `{div_rem[16], 1'b0} >= {1'b0, div_denom[16]}`). Maximum quantization error is $\le 0.5\text{ LSB} = 2^{-17} \approx 7.63 \times 10^{-6}$.

---

## 4. 20-Stage Pipeline Architecture

| Stage | Cycles | Operation |
|---|---|---|
| **Stage 1** | 1 | Register inputs and sum 5 bid / 5 ask quantities into 35-bit accumulators |
| **Stage 2** | 1 | Compute 36-bit `denom`, `zero_vol` flag, `sign`, and unsigned `diff_abs` |
| **Stage 3** | 1 | Restoring divider integer step (`q[16]`): tests `diff_abs >= denom` (handles exact `1.0`) |
| **Stages 4–19** | 16 | Restoring divider fractional steps (`q[15]` down to `q[0]`), shifting remainder left by 1 bit per stage |
| **Stage 20** | 1 | Round-half-away-from-zero, clamp to `65536`, apply `sign`, and drive `obi_out` / `valid_out` / `zero_vol_err` |

---

## 5. Verification Status

1. **Python Reference (`python/obi_reference.py`):**
   - Generated `52` deterministic + randomized test vectors in `sim/obi_vectors.txt`.
   - Verified maximum `Q2.16` quantization error = `0.00000763` ($\le 2^{-17}$ theoretical bound).
2. **Verilog Self-Checking Testbench (`verilog/tb_obi_calculator.v`):**
   - Covers equal, positive/negative imbalance, $\pm 1.0$, zero-volume error, max 32-bit inputs, rounding boundaries, back-to-back streaming, invalid input cycles, mid-pipeline reset, and external Python vectors.
   - **Compilation & Simulation Status:** **PASSED** — Compiled cleanly with `iverilog -g2001` (`Icarus Verilog 14.0`) and passed **`70 PASSED, 0 FAILED`** in `vvp`, dumping waveforms to [obi_calculator.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/obi_calculator.vcd).

### How to Re-Run Simulation & Inspect Waveforms
```powershell
cd fpga_quant_project
..\.venv\Scripts\python python\obi_reference.py --sim
gtkwave sim\obi_calculator.vcd
```
