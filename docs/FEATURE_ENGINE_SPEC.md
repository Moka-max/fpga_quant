# Unified FPGA Microstructure Feature Engine (`feature_engine`) Specification

**Status:** RTL & Python Reference Implemented | **RTL Simulation:** **PASSED (`70 PASSED, 0 FAILED`)** (`Icarus Verilog 14.0`)

---

## 1. Module Architecture & Pipeline Alignment
`feature_engine` ([feature_engine.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/feature_engine.v)) integrates all six verified calculators into a single **35-cycle, 1-vector-per-clock** synchronized pipeline without modifying any submodule:

| Submodule | Native Latency | Alignment Delay Added | Total Latency |
|---|---:|---:|---:|
| `obi_calculator` | 20 cycles | `+15` cycles | **35 cycles** |
| `weighted_obi` | 21 cycles | `+14` cycles | **35 cycles** |
| `midprice_calculator` | 1 cycle | `+34` cycles | **35 cycles** |
| `spread_calculator` | 1 cycle | `+34` cycles | **35 cycles** |
| `microprice_calculator` | 35 cycles | `+0` cycles *(critical depth)* | **35 cycles** |
| `momentum_calculator` | 2 cycles *(1 midprice + 1 mom)* | `+33` cycles | **35 cycles** |

- `window_k` is delayed by `1` cycle (`window_k_d1`) so it aligns with `midprice_calculator` output when entering `momentum_calculator`.
- `momentum_calculator` receives `valid_in = mid_v_raw`, ensuring momentum history advances **only** on valid, uncrossed mid-price observations.
- `feature_valid` tracks `valid_in` across a 35-bit shift register (`valid_pipe`), preserving individual sub-feature valid/error flags independently.

---

## 2. Port Interface

### Inputs
- `clk`, `rst` (synchronous active-high), `valid_in`
- `bid_price_0 [31:0]`, `ask_price_0 [31:0]` (`32-bit unsigned`)
- `bid_qty_0..4 [31:0]`, `ask_qty_0..4 [31:0]` (`32-bit unsigned`)
- `w_0..w_4 [7:0]` (`8-bit unsigned` WOBI weights)
- `window_k [6:0]` (`1..MAX_WINDOW`, default `MAX_WINDOW = 64`)

### Synchronized Outputs (Cycle `T + 35`)
- `feature_valid` (`1-bit`)
- `obi_out` (`signed [17:0] Q2.16`), `obi_valid`, `obi_zero_vol_err`
- `wobi_out` (`signed [17:0] Q2.16`), `wobi_valid`, `wobi_zero_vol_err`
- `mid_price_out` (`[31:0]`), `mid_valid`, `mid_invalid_err`
- `spread_out` (`signed [32:0]`), `spread_valid`, `spread_invalid_err`
- `microprice_out` (`[31:0]`), `microprice_valid`, `microprice_invalid_err`
- `momentum_out` (`signed [32:0]`), `momentum_valid`, `momentum_warmup_pending`, `momentum_window_err`

---

## 3. Resource-Width Analysis (Alignment Registers)
- `valid_pipe`: `35 × 1 = 35` FFs
- `obi` delay (`15` stages × `20` bits): `300` FFs
- `wobi` delay (`14` stages × `20` bits): `280` FFs
- `midprice` + `spread` delay (`34` stages × `69` bits): `2,346` FFs
- `momentum` delay (`33` stages × `36` bits): `1,188` FFs
- **Total alignment overhead:** `~4,149` flip-flops (plus submodule pipelines).

---

## 4. Verification Results
- **Compilation:** `iverilog -g2001` compiled all 7 RTL modules + `tb_feature_engine.v` with **0 errors / 0 warnings**.
- **Simulation:** `vvp` passed **`70 PASSED, 0 FAILED`** across `69` continuous streaming cycles (back-to-back snapshots, interleaved invalid cycles, zero-volume, crossed/locked books, momentum warmup, max `32-bit` stress, `window_k=0` error, and randomized streams) + mid-pipeline reset.
- **Waveforms:** [feature_engine.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/feature_engine.vcd).

---

## 5. Unresolved Integration Limitations
1. **AMD Vivado Synthesis & Hardware Timing:** Not yet synthesized in Vivado; actual LUT/FF/DSP counts, $F_{\max}$, and physical FPGA latency remain pending.
2. **Host-FPGA Transport Interface:** Currently verified via file-driven RTL simulation; AXI-Stream / UART / PCIe framing and backpressure (`tready`) will be added during Phase 5 hardware-software integration.
