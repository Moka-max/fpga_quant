# Five-Level FPGA Weighted OBI (`weighted_obi`) Specification

**Status:** RTL & Python Reference Implemented | **RTL Simulation:** **PASSED (`57 PASSED, 0 FAILED`)** (`Icarus Verilog 14.0`)

---

## 1. Module Overview
`weighted_obi` ([weighted_obi.v](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/verilog/weighted_obi.v)) is a synthesizable Verilog-2001, 21-stage pipelined hardware engine that computes depth-weighted Order Book Imbalance:

$$\text{WOBI} = \frac{\sum_{i=0}^{4} w_i \cdot \text{bid\_qty}_i - \sum_{i=0}^{4} w_i \cdot \text{ask\_qty}_i}{\sum_{i=0}^{4} w_i \cdot \text{bid\_qty}_i + \sum_{i=0}^{4} w_i \cdot \text{ask\_qty}_i}$$

- **Configurable Weights:** `w_0..w_4` (`8-bit unsigned`, default linear `[5, 4, 3, 2, 1]`).
- **Latency:** `21` clock cycles | **Throughput:** `1` result per clock cycle.
- **Note:** Existing exponential-decay OBI research in `hft/alpha/microstructure_features.py` is untouched; [wobi_reference.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/wobi_reference.py) provides the independent configurable-weight `Q2.16` reference.

---

## 2. Arithmetic Widths & Pipeline

| Signal | Width | Type | Max Value / Proof |
|---|---|---|---|
| `bid_qty_0..4`, `ask_qty_0..4` | 32-bit | Unsigned | $2^{32}-1$ |
| `w_0..w_4` | 8-bit | Unsigned | $255$ |
| `bp0..4_s1`, `ap0..4_s1` | 40-bit | Unsigned | $255 \times (2^{32}-1) < 2^{40}$ |
| `wbid_total_s2`, `wask_total_s2` | 43-bit | Unsigned | $5 \times 255 \times (2^{32}-1) < 2^{43}$ |
| `denom_s3`, `div_rem[0..16]` | 44-bit | Unsigned | $10 \times 255 \times (2^{32}-1) < 2^{44}$ |
| `wobi_out` | 18-bit | Signed `Q2.16` | $[-65536, +65536]$ ($-1.0$ to $+1.0$) |

- **Stage 1:** Parallel `8 × 32 → 40-bit` weighted products.
- **Stage 2:** 5-level `43-bit` weighted bid/ask summation.
- **Stage 3:** `44-bit` denominator, `sign`, `diff_abs`, and `zero_vol` detection.
- **Stages 4–20:** 17-stage fractional restoring divider (`1` integer bit + `16` fractional bits).
- **Stage 21:** Round-half-away-from-zero (`2 * rem >= denom`), clamp to `65536`, sign application, and output validation.

---

## 3. Verification Results
- **Python Reference:** `47` test vectors in [wobi_vectors.txt](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/wobi_vectors.txt), max `Q2.16` quantization error = `0.00000753` ($\le 2^{-17}$ bound).
- **Icarus Verilog 14.0 (`iverilog -g2001` + `vvp`):** **`57 PASSED, 0 FAILED`** (including `[5,4,3,2,1]` skew tests, zero-volume/zero-weight errors, max `32-bit × 255` overflow stress, back-to-back streaming, and all 47 Python vectors).
- **Waveforms:** [weighted_obi.vcd](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/weighted_obi.vcd).
