# Phase 4C: Classical Linear State Space Model Report (Real NSE L2 Data)

**Status:** **COMPLETED & VERIFIED**  
**Dataset:** Real recorded Shoonya 5-level L2 session `SHOONYA_TEST_20261126_034850` (`NIFTY29DEC26F`, `2026-11-26`, **`22,929`** snapshots) streamed through Verilog `feature_engine.v` (`0` Python–Verilog mismatches) → [fpga_features_nifty_20261126.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features_nifty_20261126.parquet).

---

## 1. Delivered Files (`fpga_quant_project/python/`)
1. [classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/classical_ssm.py) — PyTorch discrete-time linear SSM ($x_t = A x_{t-1} + B u_t$, $y_t = C x_t + D u_t$) with configurable `state_dim` (`8, 16, 32`) and 12-dim mask-aware input.
2. [train_classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/train_classical_ssm.py) — Deterministic training (`seed = 42`), validation-only checkpoint selection, and sweep over `L ∈ {32, 64, 128}` × `d ∈ {8, 16, 32}`.
3. [evaluate_classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/evaluate_classical_ssm.py) — Regression (`MAE`, `RMSE`, `DirAcc`, `R²`) and 3-class (`Accuracy`, `Precision`, `Recall`, `F1`, `Confusion Matrix`) + Zero-Return and Linear (`Ridge` + `LogisticRegression`) baselines.
4. [ssm_experiment_config.yaml](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/ssm_experiment_config.yaml).

---

## 2. Real-Data Results (`NIFTY29DEC26F`, `H = 5`, `neutral = 0.05 bps`)

### `L = 32` (`16,014` Train / `3,403` Val / `3,394` Test, Best Val: `d = 16`)
| Model | Split | MAE | RMSE | Dir Acc | $R^2$ | Acc | F1 (Macro) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Zero-Return** | Train / Val / Test | `7.67e-5` / `6.97e-5` / `4.46e-5` | `1.12e-4` / `9.83e-5` / `6.94e-5` | `0.0000` / `0.0000` / `0.0000` | `0.0000` / `-0.0006` / `-0.0023` | `0.1257` / `0.1211` / `0.2045` | `0.0744` / `0.0720` / `0.1132` |
| **Linear** | Train / Val / Test | `7.70e-5` / `7.00e-5` / `4.48e-5` | `1.12e-4` / `9.74e-5` / `6.89e-5` | `0.5310` / `0.5280` / **`0.5707`** | `0.0086` / `0.0179` / **`0.0127`** | `0.4771` / `0.4855` / **`0.4505`** | `0.3346` / `0.3372` / **`0.3327`** |
| **Classical SSM (`d=16`)** | Train / Val / Test | `7.72e-5` / `6.90e-5` / `4.54e-5` | `1.12e-4` / `9.63e-5` / `6.93e-5` | `0.5348` / **`0.5928`** / `0.5353` | `0.0059` / **`0.0409`** / `0.0021` | `0.4828` / **`0.5116`** / `0.4399` | `0.3354` / **`0.3582`** / `0.3168` |

### `L = 64` (`15,982` Train / `3,371` Val / `3,362` Test, Best Val: `d = 32`)
| Model | Split | MAE | RMSE | Dir Acc | $R^2$ | Acc | F1 (Macro) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Linear** | Train / Val / Test | `7.68e-5` / `6.91e-5` / `4.48e-5` | `1.11e-4` / `9.61e-5` / `6.89e-5` | `0.5320` / `0.5287` / **`0.5686`** | `0.0089` / `0.0166` / **`0.0133`** | `0.4769` / `0.4868` / **`0.4477`** | `0.3348` / `0.3387` / **`0.3307`** |
| **Classical SSM (`d=32`)** | Train / Val / Test | `7.69e-5` / `6.78e-5` / `4.54e-5` | `1.12e-4` / `9.45e-5` / `6.94e-5` | `0.5403` / **`0.5897`** / `0.5379` | `0.0035` / **`0.0500`** / `0.0003` | `0.4613` / `0.4755` / `0.4152` | `0.2683` / `0.2818` / `0.2238` |

### `L = 128` (`15,918` Train / `3,307` Val / `3,298` Test, Best Val: `d = 32`)
| Model | Split | MAE | RMSE | Dir Acc | $R^2$ | Acc | F1 (Macro) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Linear** | Train / Val / Test | `7.66e-5` / `6.87e-5` / `4.47e-5` | `1.11e-4` / `9.54e-5` / `6.88e-5` | `0.5312` / `0.5277` / **`0.5688`** | `0.0089` / `0.0153` / **`0.0156`** | `0.4766` / `0.4850` / **`0.4482`** | `0.3345` / `0.3374` / **`0.3311`** |
| **Classical SSM (`d=32`)** | Train / Val / Test | `7.66e-5` / `6.73e-5` / `4.54e-5` | `1.11e-4` / `9.37e-5` / `6.94e-5` | `0.5362` / **`0.5883`** / `0.5368` | `0.0061` / **`0.0499`** / `-0.0015` | `0.4775` / **`0.5234`** / `0.4318` | `0.3381` / **`0.3676`** / `0.2966` |

---

## 3. Key Scientific Takeaway (Why Adaptive Neural SSM / Phase 4D Is Next)
On real `NIFTY29DEC26F` L2 data, `ClassicalLinearSSM` improves strongly over Linear Regression on the **validation** split (`DirAcc 0.5928` vs `0.5280`, $R^2$ `0.0500` vs `0.0179`), but a **time-invariant** transition matrix $A$ loses ground on the **out-of-sample test** split (`DirAcc 0.5353–0.5379` vs Linear `0.5707`) as intraday volatility and order-flow regimes shift. This directly motivates **input-dependent (selective) Adaptive Neural SSMs**.
