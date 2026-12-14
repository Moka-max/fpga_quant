<p align="center">
  <img src="./assets/hero_banner.gif" alt="FPGA-Based Low-Latency Quantitative Trading System" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/HDL-Verilog--2001-blue?style=for-the-badge" alt="Verilog-2001"/>
  <img src="https://img.shields.io/badge/Target%20FPGA-Tang%20Nano%2020K%20(GW2AR--18)-orange?style=for-the-badge" alt="Tang Nano 20K"/>
  <img src="https://img.shields.io/badge/Simulation-Icarus%20Verilog%20%7C%20GTKWave-green?style=for-the-badge" alt="Icarus Verilog"/>
  <img src="https://img.shields.io/badge/Synthesis-Yosys%20synth__gowin%20(0%20Latches)-purple?style=for-the-badge" alt="Yosys"/>
  <img src="https://img.shields.io/badge/ML%20Model-Adaptive%20Neural%20SSM%20(PyTorch)-red?style=for-the-badge" alt="PyTorch SSM"/>
</p>

---

## Live Hardware–Software Pipeline

<p align="center">
  <img src="./assets/pipeline_animation.gif" alt="Synchronized FPGA & Neural SSM Pipeline Animation" width="100%"/>
</p>

A hardware-accelerated financial market microstructure processing and quantitative research system built in **synthesizable Verilog-2001** (targeting **Tang Nano 20K / Gowin GW2AR-18 @ 27 MHz**) paired with bit-exact Python reference models and an **Adaptive Neural State-Space Model (SSM)**.

---

## Verified RTL Architecture (Phases 3 & 5A/5B)

All RTL modules are verified against independent Python fixed-point reference models using Icarus Verilog (`iverilog -g2001` / `vvp`) with **zero bit-exact mismatches**.

| Module | File | Function | Latency | Verification |
|---|---|---|---:|---|
| **Standard OBI** | [`verilog/obi_calculator.v`](verilog/obi_calculator.v) | 5-level Order Book Imbalance (`Q2.16`, 17-stage fractional restoring divider) | 20 cycles | Self-checking TB + Python ref |
| **Weighted OBI** | [`verilog/weighted_obi.v`](verilog/weighted_obi.v) | Depth-weighted 5-level OBI (`w = [5,4,3,2,1]`, `Q2.16`) | 21 cycles | `57 PASSED, 0 FAILED` |
| **Mid-Price** | [`verilog/midprice_calculator.v`](verilog/midprice_calculator.v) | Best bid/ask midpoint | 1 cycle | `47 PASSED, 0 FAILED` |
| **Spread** | [`verilog/spread_calculator.v`](verilog/spread_calculator.v) | Bid–ask spread with crossed/locked book detection | 1 cycle | `46 PASSED, 0 FAILED` |
| **Microprice** | [`verilog/microprice_calculator.v`](verilog/microprice_calculator.v) | Liquidity-weighted fair price | 35 cycles | Self-checking TB + Python ref |
| **Momentum** | [`verilog/momentum_calculator.v`](verilog/momentum_calculator.v) | Configurable $k$-observation mid-price momentum | 1 cycle | Self-checking TB + Python ref |
| **Unified Feature Engine** | [`verilog/feature_engine.v`](verilog/feature_engine.v) | Synchronized 6-feature vector (`1 vector/clock` throughput) | 35 cycles | `70 PASSED, 0 FAILED` |
| **Signal Generator (5A)** | [`rtl/signal_generator.v`](rtl/signal_generator.v) | Q8.8 signed prediction & confidence gating, explicit expiry | 1 cycle | `162 PASSED, 0 FAILED` |
| **Risk Manager (5B)** | [`rtl/risk_manager.v`](rtl/risk_manager.v) | Independent final authority: `max_order_qty`, inventory, PnL kill-switch | 1 cycle | `163 PASSED, 0 FAILED` |

### Yosys Gowin GW2AR-18 Synthesis (`synth_gowin`, 0 Latches)

| Module | Total Cells | Flip-Flops (`DFFR`/`DFFRE`) | LUTs (`LUT1`–`LUT4`) | `ALU` | `MUX2_LUT5`–`8` |
|---|---:|---:|---:|---:|---:|
| `signal_generator` | `800` | `36` (`2 + 34`) | `327` | `81` | `250` |
| `risk_manager` | `610` | `23` (`22 + 1`) | `182` | `149` | `63` |

---

## Quantitative Research Summary (Phases 4A–4H)

- **Python–Verilog Integration (`4A`–`4B`):** Deterministic replay bridge feeding recorded 5-level NIFTY & BANKNIFTY futures snapshots through Icarus Verilog (`0` Python–Verilog feature mismatches).
- **Walk-Forward Adaptive Neural SSM (`4D`):** Across 3 full-size unseen December 2026 sessions (`n = 36,924`), the stationary-feature `AdaptiveNeuralSSM` (`2,740` params, `0 < spectral_radius(A_t) < 1`) beat `ClassicalLinearSSM` on every fold in `DirAcc`, `R²`, and `Macro-F1` (pooled moving-block bootstrap $\Delta R^2 > 0$, 95% CI excluding zero on all 3 seeds).
- **Execution & Economic Qualification (`4E`–`4H`):** Out-of-sample Information Coefficient reached **`+0.2021`** (`H=5`, NIFTY) and generalized zero-shot to BANKNIFTY (`+0.1446` to `+0.2163`), while passive limit-order simulation confirmed measurable sensitivity to cancellation latency. Net P&L remains negative after Indian F&O statutory costs, so live deployment remains **HOLD** while academic FPGA development proceeds (**Phase 5C** next).

---

## Repository Layout

- [`verilog/`](verilog/) — Synthesizable Phase 3 feature calculators, unified `feature_engine.v`, and Verilog testbenches.
- [`rtl/`](rtl/) — Phase 5A `signal_generator.v` and Phase 5B `risk_manager.v`.
- [`testbenches/`](testbenches/) — Self-checking testbenches (`tb_signal_generator.v`, `tb_risk_manager.v`).
- [`python/`](python/) — Bit-exact Python reference models, FPGA–Python interface, SSM training/walk-forward pipelines, and passive execution simulator.
- [`tests/`](tests/) — Automated `pytest` + Icarus Verilog verification suite (`tests/test_phase5.py`).
- [`docs/`](docs/) — Hardware specifications (`OBI_CALCULATOR_SPEC.md`, `FEATURE_ENGINE_SPEC.md`, `PHASE5A_5B_VERIFICATION_REPORT.md`) and Phase 4A–4H research reports.
- [`assets/`](assets/) — Animated README banners generated by [`python/generate_readme_gif.py`](python/generate_readme_gif.py).

---

## Quick Verification

```powershell
# Run Phase 5A & 5B bit-exact RTL vs Python verification (requires iverilog/vvp on PATH)
pytest tests/test_phase5.py -v -s

# Synthesize Phase 5A/5B for Gowin GW2AR-18 (Tang Nano 20K)
yosys -p "read_verilog rtl/signal_generator.v; synth_gowin -top signal_generator; stat"
yosys -p "read_verilog rtl/risk_manager.v; synth_gowin -top risk_manager; stat"
```
