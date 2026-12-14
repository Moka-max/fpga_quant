# Phase 4D Experiment 4: Multi-Session Walk-Forward Evaluation Report

**Status:** **COMPLETED (`4` Expanding-Window Folds × `3` Seeds = `12` Paired Runs)**  
**Artifacts:**
- [phase4d_walk_forward_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_walk_forward_results.json)
- [phase4d_bootstrap_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_bootstrap_results.json)
- [phase4d_stability_diagnostics.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_stability_diagnostics.json)
- [phase4d_latency_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_latency_results.json)

---

## 1. Dataset & Session Audit (`8` Recorded Sessions, `106,404` Total Snapshots)

| Session Date | Role | Contract Symbol | Rows | Sequences (`L=32`) | Class Counts `[D, N, U]` | Flag |
|---|---|---|---:|---:|---|---|
| `2026-11-23` | Dev / Train | `NIFTY23NOV26F` | `6,031` | `5,995` | `[2665, 746, 2584]` | **Nov Contract** |
| `2026-11-25` | Dev / Train | `NIFTY29DEC26F` | `18,700` | `18,664` | `[8444, 1793, 8427]` | Contract Roll |
| `2026-11-26` | Dev / Train | `NIFTY29DEC26F` | `22,929` | `22,893` | `[9695, 3129, 10069]` | — |
| `2026-11-27` | Dev / Train | `NIFTY29DEC26F` | `21,055` | `21,019` | `[9566, 2936, 8517]` | — |
| `2026-12-02` | Eval (Fold 1) | `NIFTY29DEC26F` | `19,014` | `18,978` | `[7867, 3412, 7699]` | — |
| `2026-12-03` | Eval (Fold 2) | `NIFTY29DEC26F` | `657` | `621` | `[305, 89, 227]` | **`SMALL_SAMPLE`** |
| `2026-12-04` | Eval (Fold 3) | `NIFTY29DEC26F` | `9,600` | `9,564` | `[4107, 1260, 4197]` | — |
| `2026-12-08` | Eval (Fold 4) | `NIFTY29DEC26F` | `8,418` | `8,382` | `[3492, 1894, 2996]` | — |

- All 8 sessions passed Verilog `feature_engine.v` verification with `0` Python–Verilog mismatches.
- Sequence windows and `H = 5` targets are built **independently per session** (zero cross-session boundary crossings).

---

## 2. Walk-Forward Split Definitions
- **Fold 1:** Train/Val on `Nov 23, 25, 26, 27` → Test on `2026-12-02`
- **Fold 2:** Train/Val on `Nov 23–27 + Dec 2` → Test on `2026-12-03` *(flagged `SMALL_SAMPLE`)*
- **Fold 3:** Train/Val on `Nov 23–27 + Dec 2, 3` → Test on `2026-12-04`
- **Fold 4:** Train/Val on `Nov 23–27 + Dec 2, 3, 4` → Test on `2026-12-08`
- Normalization (`mean`, `std`) and inverse-frequency class weights are fitted **strictly on each fold's Train split**.

---

## 3. Per-Session Test Metrics (3-Seed Mean ± Std for SSMs)

| Fold (Test Date) | Model | Nonzero Dir Acc | $R^2$ | RMSE | Macro-F1 |
|---|---|---:|---:|---:|---:|
| **Fold 1 (`2026-12-02`)** | Zero-Return | *undef* | `-0.0000` | `7.806e-5` | `0.1016` |
| | Ridge + BalLogReg | `0.5434` | `+0.0082` | `7.774e-5` | `0.3320` |
| | Classical SSM (`d=16`) | `0.5494 ± 0.0067` | `+0.0140 ± 0.0037` | — | `0.3542` |
| | **Adaptive SSM (`d=16`)** | **`0.5566 ± 0.0041`** | **`+0.0181 ± 0.0070`** | — | **`0.3616`** |
| **Fold 2 (`2026-12-03`, `SMALL`)** | Zero-Return | *undef* | `-0.0028` | `8.730e-5` | `0.0836` |
| | **Ridge + BalLogReg** | **`0.5779`** | **`+0.0151`** | `8.652e-5` | `0.3570` |
| | Classical SSM (`d=16`) | `0.5394 ± 0.0035` | `+0.0105 ± 0.0060` | — | `0.3113` |
| | Adaptive SSM (`d=16`) | `0.5429 ± 0.0061` | `-0.0123 ± 0.0058` | — | **`0.3669`** |
| **Fold 3 (`2026-12-04`)** | Zero-Return | *undef* | `-0.0000` | `9.507e-5` | `0.0776` |
| | Ridge + BalLogReg | `0.5478` | `+0.0141` | `9.440e-5` | `0.3471` |
| | Classical SSM (`d=16`) | `0.5533 ± 0.0107` | `+0.0218 ± 0.0049` | — | `0.3684` |
| | **Adaptive SSM (`d=16`)** | **`0.5685 ± 0.0026`** | **`+0.0526 ± 0.0060`** | — | **`0.3849`** |
| **Fold 4 (`2026-12-08`)** | Zero-Return | *undef* | `-0.0006` | `7.376e-5` | `0.1229` |
| | Ridge + BalLogReg | `0.5611` | `+0.0020` | `7.366e-5` | `0.3383` |
| | Classical SSM (`d=16`) | `0.5743 ± 0.0057` | `+0.0089 ± 0.0048` | — | `0.3453` |
| | **Adaptive SSM (`d=16`)** | **`0.5813 ± 0.0017`** | **`+0.0317 ± 0.0039`** | — | **`0.3518`** |

---

## 4. Pooled Paired Moving-Block Bootstrap (`Adaptive − Classical`, Excl. `Dec 3`, `n = 36,924`, `block = 32`)

| Seed | $\Delta$ Dir Acc (`95% CI`) | $\Delta R^2$ (`95% CI`) | $\Delta$ Macro-F1 (`95% CI`) |
|---:|---|---|---|
| `42` | `+0.00813` (`[-0.00103, +0.01922]`) | **`+0.01977`** (`[+0.01006, +0.02946]`) | **`+0.01270`** (`[+0.00359, +0.02163]`) |
| `101` | `+0.00842` (`[-0.00140, +0.01728]`) | **`+0.01392`** (`[+0.00408, +0.02336]`) | **`+0.01383`** (`[+0.00484, +0.02311]`) |
| `202` | **`+0.01119`** (`[+0.00176, +0.02132]`) | **`+0.01689`** (`[+0.00813, +0.02470]`) | `-0.00378` (`[-0.01443, +0.00638]`) |

*Note: Block bootstrap accounts for temporal dependence within overlapping 32-step windows, but pooled CIs across 3 full-size December days do not replace independent-session variance across 20+ days.*

---

## 5. Adaptive Transition Stability Diagnostics
- **Contraction Verified (`0 < spectral_radius(A_t) < 1`):** `True` across **100%** of valid timesteps in all 4 evaluation sessions and all 3 seeds (`invalid_timesteps = 0`).
- **Max Spectral Radius (`= ||A_t||_2 = max_i A_t`):** `0.9923` (`Dec 2`), `0.9860` (`Dec 3`), `0.9948` (`Dec 4`), `0.9917` (`Dec 8`).
- **Max Hidden-State Norm (`||h_t||_2`):** `4.811` (`Dec 2`), `4.939` (`Dec 3`), `4.787` (`Dec 4`), `4.935` (`Dec 8`) — zero state explosion.

---

## 6. Standardized CPU Batch-Size-1 Latency Benchmark (`torch.set_num_threads(1)`, `warmup=50`, `timed=500`)

| Model | Params | Memory | Median (µs) | Mean (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|
| **Classical Linear SSM** | `564` | `2.20 KB` | **`1,319.0 µs`** | **`1,357.1 µs`** | `2,120.7 µs` | `2,641.2 µs` |
| **Adaptive Neural SSM** | `2,740` | `10.70 KB` | `4,409.8 µs` | `4,652.9 µs` | `6,963.1 µs` | `8,617.1 µs` |

---

## 7. Limitations & Unresolved Data-Quality Issues
1. **Contract Roll:** `2026-11-23` is `NIFTY23NOV26F`, while `2026-11-25`–`2026-12-08` are `NIFTY29DEC26F`.
2. **Shoonya 1-Second Timestamp Granularity:** Multiple sub-second L2 updates share 1-second `exchange_time_ns` values; ordering relies on `receive_time_ns`.
3. **Small Session (`Dec 3`):** `657` rows (`621` sequences) is too small for reliable standalone conclusions.
4. **No Transaction-Cost / Execution Simulation:** Evaluates statistical predictability only, not net trading profitability.

---

## 8. GO / NO-GO Research Conclusion
- **Research Hypothesis (`GO`):** With stationary bps features and expanding multi-session training (`4–7` prior sessions), **`AdaptiveNeuralSSM` outperformed `ClassicalLinearSSM` on all 3 full-size December evaluation sessions** (`Dec 2, Dec 4, Dec 8`) in `DirAcc`, `R²`, and `Macro-F1`, with **statistically significant positive $\Delta R^2$** (`+0.0139` to `+0.0198`, 95% block-bootstrap CI excluding zero on all 3 seeds) and **100% verified contractive stability**.
- **Live Trading / Production (`NO-GO`):** `4` evaluation days (including `1` small session) are not yet sufficient for live deployment, and `AdaptiveNeuralSSM` costs `3.34×` more CPU `BS=1` latency (`4.41 ms` vs `1.32 ms`) without transaction-cost backtesting yet.
