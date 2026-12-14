# Phase 4D Experiment 2: Stationary Feature Representation & Balanced Classification

**Status:** **COMPLETED (`L = 32, d = 16, seed = 42`)**  
**Splits:** Train (`18,307`) & Val (`4,545`) from `2026-11-26` | Cross-Session Test (`21,019`) from `2026-11-27` (`H = 5`, `neutral = 5e-6`).  
**Preservation:** All Phase 1–4C files, FPGA RTL, raw data, and prior results (`phase4c_classical_ssm_results.json`, `phase4d_smoke_results.json`, `phase4d_cross_session_results.json`) remain untouched.

---

## 1. Delivered Modules (`fpga_quant_project/python/`)
1. [stationary_features.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/stationary_features.py) — Causal bps features: `obi`, `wobi`, `mid_ret_bps`, `spread_bps`, `microprice_bias_bps`, `momentum_bps` with explicit `NaN` masking + boolean validity masks.
2. [stationary_dataset.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/stationary_dataset.py) — Session-isolated feature/target/sequence builder, Train-only scaler, and Train-only inverse-frequency class weights `[0.7691, 2.7001, 0.7522]`.
3. [run_stationary_experiment.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/run_stationary_experiment.py) — Fair comparison runner saving [phase4d_stationary_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_stationary_results.json).

---

## 2. Out-of-Sample Cross-Session Test Results (`2026-11-27`, `n = 21,019`)

### Regression Evaluation
| Model | MAE | RMSE | $R^2$ | Mean Bias | Nonzero Dir Acc | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| **Zero-Return** | `6.462e-05` | `9.566e-05` | `-0.0005` | `+2.23e-06` | *undefined* | `0.00` |
| **Ridge + BalLogReg** | `6.548e-05` | `9.570e-05` | `-0.0015` | `+3.67e-06` | `51.96%` | `1.00` |
| **Classical SSM (`d=16`)** | `6.533e-05` | **`9.535e-05`** | **`+0.0059`** | `+6.81e-06` | **`53.24%`** | `1.00` |
| **Adaptive SSM (`d=16`)** | `6.644e-05` | `9.593e-05` | `-0.0062` | `+8.42e-06` | `52.47%` | `1.00` |

### Balanced 3-Class Classification Evaluation (Actual Test Counts: `[9566, 2936, 8517]`)
| Model | Predicted `[D, N, U]` | 3-Class Acc | Macro-F1 | Per-Class Recall `[D, N, U]` |
|---|---|---:|---:|---|
| **Zero-Return** | `[0, 21019, 0]` | `0.1397` | `0.0817` | `[0.000, 1.000, 0.000]` |
| **Ridge + BalLogReg** | `[4604, 10457, 5958]` | `0.3177` | `0.3156` | `[0.233, 0.538, 0.337]` |
| **Classical SSM (`d=16`)** | `[5972, 8873, 6174]` | **`0.3562`** | **`0.3484`** | `[0.308, 0.488, 0.364]` |
| **Adaptive SSM (`d=16`)** | `[3791, 10776, 6452]` | `0.3169` | `0.3136` | `[0.198, 0.573, 0.362]` |

### Footprint & CPU Inference (`21,019` Test Sequences)
- **Classical SSM (`d=16`):** `564` params (`2.20 KB`), `35.10 ms` batch (`1.67 µs/sample`, `598,874 samples/sec`).
- **Adaptive SSM (`d=16`):** `2,740` params (`10.70 KB`), `187.70 ms` batch (`8.93 µs/sample`, `111,985 samples/sec`).

---

## 3. Impact vs. Experiment 1 (Raw Price Levels + Unweighted Loss)
1. **Stationary Features Fixed the Distribution-Shift Collapse:**
   - `AdaptiveSSM` Test $R^2$ improved from `-0.0453` → **`-0.0062`** (7.3× smaller negative residual) and prediction bias dropped from `+2.03e-05` → **`+8.42e-06`**, while `nonzero_dir_acc` rose from `51.16%` → **`52.47%`**.
   - `ClassicalSSM` Test $R^2$ improved from `+0.0002` → **`+0.0059`** (`29×` higher) and `nonzero_dir_acc` rose from `52.97%` → **`53.24%`**.
2. **Balanced Loss Fixed Zero-`NEUTRAL` Predictions:**
   - All three trained classifiers now predict all three classes (`NEUTRAL` recall `0.488–0.573`), with `ClassicalSSM` achieving the highest `Macro-F1 = 0.3484`.
3. **Model Comparison:**
   - Even after fixing price-level stationarity, **`ClassicalLinearSSM` (`d=16`) outperformed `AdaptiveNeuralSSM` (`d=16`)** on every out-of-sample test metric (`R²`, `RMSE`, `nonzero_dir_acc`, `Macro-F1`) with `4.9×` fewer parameters and `5.3×` faster inference.

---

## 4. GO / NO-GO Assessment
- **Stationary Feature Pipeline:** **`GO`** — keep the causal bps representation and balanced evaluation as the permanent baseline going forward.
- **Claiming Adaptive Neural SSM Superiority:** **`NO-GO`** — current evidence across two sessions shows `ClassicalLinearSSM` outperforms `AdaptiveNeuralSSM` out-of-sample. Next steps before any architecture claims: multi-seed evaluation (`42, 101, 202`), checking whether `AdaptiveNeuralSSM` is under-regularized/over-parameterized (`2,740` vs `564` params), and expanding to `10+` independent recorded sessions.
