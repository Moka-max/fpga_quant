# Phase 4D: Cross-Session Generalization Experiment Design & Audit

**Status:** **AUDIT COMPLETE — EXPERIMENT READY TO RUN**  
**Experiment Type:** Cross-Day Out-of-Sample Generalization (`2026-11-26` → `2026-11-27`)  
**GO / NO-GO Recommendation:**
- **Experiment Execution:** **`RESEARCH GO`** (both datasets are clean, non-overlapping, and verified against Verilog `feature_engine.v` with `0` mismatches).
- **Generalization / Deployment Claims:** **`CLAIM NO-GO`** (`2` sessions = only `1` out-of-sample test day; insufficient for statistical generalization claims).

---

## 1. Independent Dataset Audit

| Metric | Dataset 1 (`2026-11-26`) | Dataset 2 (`2026-11-27`) |
|---|---|---|
| **Parquet File** | [fpga_features_nifty_20261126.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features_nifty_20261126.parquet) | [fpga_features_nifty_20261127.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features_nifty_20261127.parquet) |
| **Instrument** | `NIFTY29DEC26F` | `NIFTY29DEC26F` |
| **Total Observations** | `22,929` | `21,055` |
| **Valid `feature_valid` Rows** | `22,929` (`0` invalid cycles) | `21,055` (`0` invalid cycles) |
| **Invalid Feature Counts** | `obi/wobi/mid/spread/microprice: 0`, `momentum: 5` (warmup) | `obi/wobi/mid/spread/microprice: 0`, `momentum: 5` (warmup) |
| **`exchange_time_ns` Range** | `1795664930000000000` – `1795687204000000000` (`22,274 s` / `6.19 h`) | `1795751105000000000` – `1795772421000000000` (`21,316 s` / `5.92 h`) |
| **`exchange_time_ns` Monotonic** | `True` | `True` |
| **Duplicate `exchange_time_ns`** | `5,894` *(1-second Shoonya `ft` granularity)* | `5,147` *(1-second Shoonya `ft` granularity)* |
| **`sequence_id` Range** | `(0, 0)` *(Shoonya feed omits seq IDs)* | `(0, 0)` *(Shoonya feed omits seq IDs)* |
| **`mid_price` Min / Max / Mean** | `25,834.45` / `26,090.25` / `25,989.97` | `25,702.40` / `25,999.50` / `25,822.14` |

### Cross-Session Integrity Check
- **Timestamp Overlap:** **`0`** shared `exchange_time_ns` values between Dataset 1 and Dataset 2.
- **Inter-Session Gap:** **`17.75 hours`** between `2026-11-26` market close and `2026-11-27` market open.
- **Verdict:** Both sessions are strictly disjoint, chronologically ordered, and free of cross-session duplication. Duplicate `exchange_time_ns` within each session reflect Shoonya's 1-second timestamp resolution rather than duplicate events; row order is preserved by `receive_time_ns` and `snapshot_index`.

---

## 2. Session-Aware Split & Anti-Leakage Design
1. **No Naive Concatenation:** Each session is loaded, target-generated (`H = 5`, `neutral_threshold = 5e-6`), and windowed (`seq_len = 32`) **independently** so **zero** causal sequences or target horizons ever cross the overnight `2026-11-26 → 2026-11-27` boundary.
2. **Chronological Split:**
   - **Train:** First `80%` of Session 1 (`2026-11-26`).
   - **Purge Gap:** `H = 5` observations after Train end.
   - **Validation (for early stopping & model selection only):** Remaining `20%` of Session 1 (`2026-11-26`).
   - **Cross-Session Out-of-Sample Test:** `100%` of Session 2 (`2026-11-27`) — never seen during training, normalization, or hyperparameter selection.
3. **Normalization:** `mean` and `std` for all 6 FPGA features (`obi`, `wobi`, `mid_price`, `spread`, `microprice`, `momentum`) are fitted **exclusively on Session 1 Train valid observations**. Notice `mid_price` mean shifts by `-167.83` points (`25,989.97 → 25,822.14`) across days, making cross-session evaluation a true test of price-level shift robustness.

---

## 3. Models & Evaluation Protocol
All four models are evaluated under identical inputs, masks, targets (`H = 5`, `neutral = 5e-6`), and metrics (`Directional Accuracy`, `R²`, `MAE`, `RMSE`, `Macro-F1`, `Confusion Matrix`, `Inference Latency`):
1. **Zero-Return Baseline**
2. **Ridge Regression + Logistic Regression Baseline** (last-step features + mask)
3. **Classical Linear SSM** (`state_dim = 16`)
4. **Adaptive Neural SSM** (`state_dim = 16`, contractive $\Delta_t, A_t, B_t, C_t$)

---

## 4. Credible Multi-Session Requirement
- **Current Coverage:** `2` sessions (`1` train/val session + `1` test session).
- **Additional Sessions Needed:** At least **`8–10` additional independent sessions** (`10–12` total, e.g., `4–6` train, `2–3` val, `4–5` test) for credible multi-day ML generalization, and **`≥ 20` sessions** (matching `ALPHA3_FROZEN_RESEARCH_PROTOCOL.md`) for statistically robust regime/bootstrap evaluation.
- *(Note: `data/recorded_test/` already contains additional recorded sessions such as `2026-11-23`, `2026-11-25`, `2026-12-02`, `2026-12-04`, and `2026-12-08` ready to be streamed through `feature_dataset.py`.)*
