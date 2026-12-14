# Phase 4E: Economic Validation & Transaction-Cost Backtest Report

**Status:** **COMPLETED (`n = 36,924` Pooled OOS Observations across `Dec 2, Dec 4, Dec 8`)**  
**Artifacts:** [run_phase4e_backtest.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/run_phase4e_backtest.py), [phase4e_backtest_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4e_backtest_results.json)

---

## 1. Out-of-Sample Information Coefficient (3-Seed Ensemble)
- **Classical Linear SSM (`d=16`):** **`IC = +0.1378`**
- **Adaptive Neural SSM (`d=16`):** **`IC = +0.2021`** (`+46.7%` higher OOS IC)

---

## 2. Non-Overlapping `H = 5` Backtest Across Cost Scenarios

| Threshold $\tau$ | Cost Scenario | Classical Trades | Classical Avg Net | Classical PF | Adaptive Trades | Adaptive Avg Net | Adaptive PF | Adaptive Max DD |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0.0 bps` | `0.00 bps` (Gross) | `7,385` | `+0.091 bps` | `1.39` | `7,385` | **`+0.113 bps`** | **`1.52`** | `-23.1 bps` |
| `0.0 bps` | `2.19 bps` (Prop F&O) | `7,385` | `-2.099 bps` | `0.00` | `7,385` | `-2.077 bps` | `0.00` | `-15,337.0 bps` |
| `0.0 bps` | `5.67 bps` (Nov 2026 STT) | `7,385` | `-5.581 bps` | `0.00` | `7,385` | `-5.559 bps` | `0.00` | `-41,051.6 bps` |
| `0.5 bps` | `0.00 bps` (Gross) | `14` | `+0.314 bps` | `1.95` | `254` | **`+0.795 bps`** | **`7.08`** | `-2.9 bps` |
| `0.5 bps` | `2.19 bps` (Prop F&O) | `14` | `-1.876 bps` | `0.01` | `254` | `-1.395 bps` | `0.05` | `-354.3 bps` |
| `1.0 bps` | `0.00 bps` (Gross) | `0` | `0.000 bps` | `0.00` | `20` | **`+1.315 bps`** | **`11.91`** | `-1.9 bps` |
| `1.0 bps` | `2.19 bps` (Prop F&O) | `0` | `0.000 bps` | `0.00` | `20` | `-0.875 bps` | `0.14` | `-17.5 bps` |
| `1.5+ bps` | All | `0` | `—` | `—` | `0` | `—` | `—` | `—` |

---

## 3. Key Economic Conclusion & GO / NO-GO
1. **Signal Is Real (`IC = +0.2021`, Gross `PF = 1.52` to `11.91`):** `AdaptiveNeuralSSM` extracts genuinely stronger directional microstructure signal than `ClassicalLinearSSM`.
2. **Net Profitability (`NO-GO` at `H = 5`):** Even at `tau = 1.0 bps` (`+1.315 bps` gross), `H = 5` market-order trades cannot overcome `2.19 bps` (Prop F&O) or `5.672 bps` (Nov 2026 STT) round-trip statutory costs.
3. **Next Step Before Phase 5 RTL:** Test longer holding horizons (`H = 60..180` steps) or passive spread-capturing execution to clear the `2.19 bps` hurdle.
