# Phase 4G: Passive Limit-Order Execution Report

**Status:** **COMPLETED (`Dec 2, Dec 4, Dec 8` OOS, `H = 5` `AdaptiveNeuralSSM` 3-Seed Ensemble)**  
**Artifacts:** [passive_execution_engine.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/passive_execution_engine.py), [run_phase4g_passive_eval.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/run_phase4g_passive_eval.py), [phase4g_passive_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4g_passive_results.json)

---

## 1. Pooled Execution Comparison (Experiments A–E, `Dec 2, Dec 4, Dec 8`)

| Strategy | Placed | Fill Rate | Round-Trips | Gross (`0 bps`) Net PnL (Exp/RT) | Prop F&O (`2.19 bps`) Net PnL (Exp/RT) | Nov 2026 STT (`5.672 bps`) Net PnL (Exp/RT) |
|---|---:|---:|---:|---|---|---|
| **A: Market Orders** | `1,702` | `100.00%` | `851` | `-992.7 bps` (`-1.167 bps`) | `-2,856.4 bps` (`-3.357 bps`) | `-5,819.6 bps` (`-6.839 bps`) |
| **B: Passive Limit** | `945` | `40.85%` | `192` | `+160.3 bps` (`+0.835 bps`) | `-260.2 bps` (`-1.355 bps`) | `-928.8 bps` (`-4.837 bps`) |
| **C: Passive + Cancel** | `1,108` | `31.23%` | `172` | `+18.3 bps` (`+0.106 bps`) | `-358.4 bps` (`-2.084 bps`) | `-957.3 bps` (`-5.566 bps`) |
| **D: Passive + Adv Shield** | `1,110` | `31.35%` | `173` | `+1.3 bps` (`+0.007 bps`) | `-377.6 bps` (`-2.183 bps`) | `-980.0 bps` (`-5.665 bps`) |
| **E: Adaptive Passive** | `4,187` | `32.79%` | `687` | **`+836.2 bps` (`+1.217 bps`)** | **`-668.4 bps` (`-0.973 bps`)** | **`-3,060.5 bps` (`-4.455 bps`)** |

---

## 2. Per-Session Breakdown & Post-Fill Adverse Selection (`2.19 bps` Prop F&O)

| Strategy | Session | Round-Trips | Fill Rate | Net PnL | Expectancy/RT | Profit Factor | Mean `t+5` Markout |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_MARKET` | `2026-12-02` | `450` | `100.00%` | `-1,470.0 bps` | `-3.267 bps` | `0.00` | `-0.574 bps` |
| `A_MARKET` | `2026-12-04` | `227` | `100.00%` | `-832.1 bps` | `-3.666 bps` | `0.00` | `-0.763 bps` |
| `A_MARKET` | `2026-12-08` | `174` | `100.00%` | `-554.3 bps` | `-3.186 bps` | `0.00` | `-0.543 bps` |
| `B_PASSIVE` | `2026-12-02` | `118` | `43.41%` | `-206.3 bps` | `-1.749 bps` | `0.44` | `+0.637 bps` |
| `B_PASSIVE` | `2026-12-04` | `42` | `44.50%` | `-66.2 bps` | `-1.576 bps` | `0.63` | `+0.794 bps` |
| `B_PASSIVE` | `2026-12-08` | `32` | `30.77%` | **`+12.3 bps`** | **`+0.385 bps`** | **`1.14`** | `+0.453 bps` |
| `E_ADAPTIVE` | `2026-12-02` | `385` | `33.73%` | `-494.3 bps` | `-1.284 bps` | `0.19` | `+0.450 bps` |
| `E_ADAPTIVE` | `2026-12-04` | `194` | `31.60%` | `-81.3 bps` | `-0.419 bps` | `0.62` | `+0.779 bps` |
| `E_ADAPTIVE` | `2026-12-08` | `108` | `31.81%` | `-92.7 bps` | `-0.858 bps` | `0.27` | `+0.354 bps` |

---

## 3. Sensitivity Sweep (`E_ADAPTIVE` at `2.19 bps` Prop F&O)
Across all `24` combinations (`quote_offset ∈ {0, 1}` ticks, `queue_fraction ∈ {0.25, 0.50, 0.75}`, `partial_fill ∈ {0.5, 1.0}`, `max_inventory ∈ {1, 3}`):
- **Best Expectancy:** `quote_offset=0, queue_fraction=0.25, partial_fill=1.0, max_inv=3` → `748` RTs, **`-678.6 bps` (`-0.907 bps/RT`)**.
- **Zero combinations** achieved positive net PnL at `2.19 bps` or `5.672 bps`.

---

## 4. Acceptance Criteria & GO / NO-GO Decision
| Criterion | Result | Status |
|---|---|---|
| Positive Net PnL after realistic fees (`2.19 bps` / `5.672 bps`) | `-668.4 bps` / `-3,060.5 bps` (`E_ADAPTIVE`) | **FAIL** |
| Positive OOS net expectancy | `-0.973 bps/RT` (`-0.907 bps` best sensitivity) | **FAIL** |
| Explicit accounting for unfilled/cancelled orders & no look-ahead | Enforced (`32.79%` fill rate, L2 queue depletion) | **PASS** |
| Post-fill adverse selection analysis | Flipped `-0.54..-0.76 bps` → **`+0.35..+0.79 bps`** | **PASS** |
| Comparison vs. market-order baseline | `E_ADAPTIVE` improved gross by **`+2.384 bps/RT`** | **PASS** |

- **Decision:** **`NO-GO` for economic profitability / live deployment; `WAIT` on trading RTL.**
- **Root Cause:** `AdaptiveNeuralSSM` + passive execution successfully flips gross expectancy from `-1.167 bps` (`A_MARKET`) to **`+1.217 bps/RT`** (`+836.2 bps` gross) and eliminates adverse selection (`+0.35` to `+0.79 bps` post-fill markout), but on `NIFTY29DEC26F` (~`₹25,900`), a `0.19–0.39 bps` tick spread plus `H = 5` drift (`+1.22 bps` total) cannot clear the fixed **`2.19–5.672 bps`** Indian F&O statutory tax floor.
