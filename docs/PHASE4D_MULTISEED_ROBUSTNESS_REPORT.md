# Phase 4D Experiment 3: Multi-Seed Robustness & Adaptive Dynamics Report

**Status:** **COMPLETED (`L = 32, d = 16, seeds = [42, 101, 202]`)**  
**Splits:** Stationary bps features (`2026-11-26` Train `18,307` / Val `4,545` → `2026-11-27` Test `21,019`, `H = 5`, `neutral = 5e-6`).  
**Artifacts:** [phase4d_multiseed_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_multiseed_results.json), checkpoints in `sim/models_multiseed/`, predictions in `sim/predictions_multiseed/`.

---

## 1. Cross-Session Test Summary (Mean ± Std across Seeds `[42, 101, 202]`)

| Model | Params | Nonzero Dir Acc | Test $R^2$ | RMSE | MAE | Mean Bias | Macro-F1 | Latency (µs/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ridge + BalLogReg** | — | `0.5196 ± 0.0000` | `-0.0015 ± 0.0000` | `9.570e-5 ± 0.00` | `6.548e-5 ± 0.00` | `+3.67e-6` | `0.3156 ± 0.0000` | `0.41` |
| **Classical Linear SSM** | `564` | `0.5217 ± 0.0119` | `-0.0007 ± 0.0058` | `9.567e-5 ± 2.77e-7` | `6.580e-5 ± 4.03e-7` | `+8.93e-6 ± 2.24e-6` | **`0.3241 ± 0.0312`** | `5.53` |
| **Adaptive Neural SSM** | `2,740` | **`0.5377 ± 0.0113`** | **`+0.0025 ± 0.0115`** | **`9.551e-5 ± 5.52e-7`** | `6.611e-5 ± 6.37e-7` | `+5.51e-6 ± 2.67e-6` | `0.3240 ± 0.0102` | `26.10` |

### Per-Class Mean Precision & Recall (`[DOWN, NEUTRAL, UP]`)
- **Ridge + BalLogReg:** Precision `[0.483, 0.151, 0.482]` | Recall `[0.233, 0.538, 0.337]`
- **Classical Linear SSM:** Precision `[0.487, 0.159, 0.507]` | Recall `[0.284, 0.559, 0.300]`
- **Adaptive Neural SSM:** Precision `[0.498, 0.159, 0.492]` | Recall `[0.283, 0.565, 0.296]`

---

## 2. Paired Differences (`Adaptive SSM − Classical SSM` per Seed)

| Seed | $\Delta$ Nonzero Dir Acc | $\Delta R^2$ | $\Delta$ RMSE | $\Delta$ Macro-F1 |
|---:|---:|---:|---:|---:|
| `42` | `-0.0077` (`-0.77 pp`) | `-0.0121` | `+5.77e-7` | `-0.0347` |
| `101` | **`+0.0347`** (`+3.47 pp`) | **`+0.0187`** | **`-8.98e-7`** | `-0.0009` |
| `202` | **`+0.0209`** (`+2.09 pp`) | **`+0.0029`** | **`-1.39e-7`** | **`+0.0354`** |

**Initialization Sensitivity Finding:** Seed `42` alone gave a misleading picture (`Classical` had its best seed while `Adaptive` had its worst). Across all 3 seeds, `AdaptiveNeuralSSM` beats `ClassicalLinearSSM` on **2 of 3 seeds** (`101` and `202`) and achieves a higher 3-seed mean `DirAcc` (`53.77%` vs `52.17%`) and `R²` (`+0.0025` vs `-0.0007`), with 3× lower `Macro-F1` variance (`±0.0102` vs `±0.0312`)—but higher `R²` variance (`±0.0115` vs `±0.0058`).

---

## 3. Adaptive Transition Dynamics Inspection (`2026-11-27` Test)

| Seed | $\|h_t\|_2$ Mean ± Std (Max) | $A_t$ Mean ± Std (Min–Max) | Within-Seq $\sigma_t(A_t)$ | $\Delta_t$ Mean ± Std | $\text{corr}(A_t, |\text{OBI}|)$ | $\text{corr}(A_t, \sigma_{\text{ret}})$ |
|---:|---|---|---|---|---:|---:|
| `42` | `4.041 ± 0.038` (`4.256`) | `0.593 ± 0.019` (`0.551–0.659`) | `0.014` | `0.759 ± 0.039` | `-0.057` | `+0.262` |
| `101` | `4.094 ± 0.099` (`4.432`) | `0.622 ± 0.050` (`0.497–0.730`) | `0.042` | `0.730 ± 0.123` | `-0.046` | `+0.060` |
| `202` | `3.795 ± 0.101` (`4.713`) | `0.537 ± 0.024` (`0.449–0.601`) | `0.019` | `0.974 ± 0.072` | `+0.000` | `-0.115` |

- **Stability:** Strictly contractive across all seeds (`A_t ∈ [0.449, 0.730]`, `||h_t||_2 ≤ 4.71`, zero numerical instability).
- **Adaptivity:** `A_t` varies genuinely within sequences (`σ_t = 0.014–0.042`), but its correlation with volatility (`+0.262`, `+0.060`, `-0.115`) is **not consistent across random initializations**.

---

## 4. Conclusion
`AdaptiveNeuralSSM` shows **promising but not yet statistically decisive** improvement over `ClassicalLinearSSM` (`+1.60 pp` mean `DirAcc`, `+0.0032` mean `R²`, winning `2/3` seeds) at `4.9×` more parameters (`2,740` vs `564`) and `4.7×` higher CPU inference latency (`26.10 µs` vs `5.53 µs`). **Keep `ClassicalLinearSSM` as the lightweight reference baseline and `AdaptiveNeuralSSM` as the active research candidate**, and expand evaluation to **10+ independent trading sessions** before making any architecture superiority or trading claims.
