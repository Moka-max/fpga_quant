# FPGA Microprice & Momentum Calculators Specification

**Status:** RTL & Python Reference Implemented | **RTL Simulation:** **PASSED** (`Icarus Verilog 14.0`)

---

## 1. `microprice_calculator`
- **File:** [microprice_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/microprice_calculator.v)
- **Algebraic Formulation (Overflow-Free):**
  $$P_{\text{micro}} = P_{\text{bid}} + \left\lfloor \frac{(P_{\text{ask}} - P_{\text{bid}}) \cdot Q_{\text{bid}} + \lfloor (Q_{\text{bid}} + Q_{\text{ask}}) / 2 \rfloor}{Q_{\text{bid}} + Q_{\text{ask}}} \right\rfloor$$
- **Arithmetic & Overflow Analysis:**
  - `bid_price_0`, `ask_price_0`, `bid_qty_0`, `ask_qty_0`: `32-bit unsigned`.
  - `denom = Q_bid + Q_ask`: `33-bit unsigned` (max $2^{33}-2$).
  - `dividend = (P_ask - P_bid) * Q_bid + (denom >> 1)`: `64-bit unsigned` (max $(2^{32}-1)^2 + (2^{32}-1) = (2^{32}-1)\cdot 2^{32} < 2^{64}$).
  - `offset`: `32-bit unsigned` via **32-stage pipelined restoring divider**; `microprice_out = P_bid + offset` is strictly bounded in $[P_{\text{bid}}, P_{\text{ask}}] \subset [0, 2^{32}-1]$.
- **Invalid Book Handling:** `bid == 0 || ask == 0 || bid >= ask || denom == 0` $\rightarrow$ `microprice_out = 0`, `valid_out = 0`, `invalid_err = 1`.
- **Latency:** `35` clock cycles | **Throughput:** `1` result/clock cycle.
- **Verification:** **`52 PASSED, 0 FAILED`** ([tb_microprice_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/tb_microprice_calculator.v), [microprice_calculator.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/microprice_calculator.vcd)).

---

## 2. `momentum_calculator`
- **File:** [momentum_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/momentum_calculator.v)
- **Formula:** $M_t = P_t - P_{t-k}$ (`window_k` configurable `1..MAX_WINDOW`, default `MAX_WINDOW = 64`).
- **Arithmetic & Control:**
  - `price_in`: `32-bit unsigned`; `momentum_out`: `33-bit signed` (handles full `±(2^32 - 1)` swings without overflow).
  - `valid_in = 0` holds the history buffer unchanged so invalid cycles do not corrupt the $k$-valid-observation window.
  - Emits `warmup_pending = 1` until `k` valid prior samples exist; emits `window_err = 1` if `window_k == 0 || window_k > MAX_WINDOW`.
- **Latency:** `1` clock cycle | **Throughput:** `1` result/clock cycle.
- **Verification:** **`67 PASSED, 0 FAILED`** ([tb_momentum_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/tb_momentum_calculator.v), [momentum_calculator.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/momentum_calculator.vcd)).
