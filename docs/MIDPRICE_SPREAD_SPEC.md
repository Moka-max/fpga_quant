# FPGA Mid-Price & Spread Calculators Specification

**Status:** RTL & Python Reference Implemented | **RTL Simulation:** **PASSED** (`Icarus Verilog 14.0`)

---

## 1. `midprice_calculator`
- **File:** [midprice_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/midprice_calculator.v)
- **Formula:** $\text{MidPrice} = \lfloor (\text{bid\_price\_0} + \text{ask\_price\_0} + 1) / 2 \rfloor$ (round-half-up)
- **Arithmetic:** `32-bit unsigned` price inputs (e.g., paise or `Q24.8`), `34-bit` intermediate sum (overflow-free), `32-bit unsigned` `mid_price_out`.
- **Invalid Book Handling:** `bid == 0 || ask == 0 || bid >= ask` $\rightarrow$ `mid_price_out = 0`, `valid_out = 0`, `invalid_err = 1`.
- **Latency:** `1` clock cycle | **Throughput:** `1` result/clock cycle.
- **Verification:** **`47 PASSED, 0 FAILED`** ([tb_midprice_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/tb_midprice_calculator.v), [midprice_calculator.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/midprice_calculator.vcd)).

---

## 2. `spread_calculator`
- **File:** [spread_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/spread_calculator.v)
- **Formula:** $\text{Spread} = \text{ask\_price\_0} - \text{bid\_price\_0}$ (`33-bit signed`)
- **Arithmetic:** `32-bit unsigned` price inputs, `33-bit signed` `spread_out` (captures negative spreads on crossed books).
- **Invalid Book Handling:** `bid == 0 || ask == 0 || bid >= ask` $\rightarrow$ `valid_out = 0`, `invalid_err = 1` (`spread_out` = `0` on zero-price, or signed `ask - bid` on crossed/locked books).
- **Latency:** `1` clock cycle | **Throughput:** `1` result/clock cycle.
- **Verification:** **`46 PASSED, 0 FAILED`** ([tb_spread_calculator.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/tb_spread_calculator.v), [spread_calculator.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/spread_calculator.vcd)).
