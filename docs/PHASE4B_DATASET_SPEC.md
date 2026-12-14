# Phase 4B: Neural SSM Dataset Pipeline & Audit Specification

**Status:** **VALIDATED (`0` Leakage, `L = 32, 64, 128` Generated)**  
**Important Disclosure:** All datasets generated in this phase come from **synthetic validation order books** (`symbol = NIFTY_TEST`), NOT real recorded NSE market data. No trading profitability or real-market model performance is claimed.

---

## 1. Existing Data Audit (`fpga_features.parquet`)
Inspected [fpga_features.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features.parquet) without modifying it:
1. **Data Origin:** `100%` generated validation test data (`symbol = NIFTY_TEST` from `build_validation_snapshots()`).
2. **Why `212` Rows:** `build_validation_snapshots(num_normal=200)` creates `4` curated edge-case snapshots (`OK`, `ZERO_VOLUME`, `CROSSED_OR_LOCKED` ×2) + `200` normal snapshots = `204` snapshots; `interleave_invalid=25` inserts `floor(204 / 25) = 8` `INVALID_CYCLE` rows → `204 + 8 = 212`.
3. **Timestamp Ordering:** `exchange_time_ns` is monotonically non-decreasing (`1765000000000000000` to `1765000020400000000`, `20.4 s` at `100 ms` steps).
4. **Invalid Feature Representation:** Invalid observations in the raw Parquet hold `0`/`0.0` paired with `*_valid = False` (`obi`: 9 invalid, `wobi`: 9, `mid_price`: 10, `spread`: 10, `microprice`: 11, `momentum`: 15). Phase 4B explicitly masks these to `NaN` in `X_raw` with a companion boolean `X_mask`.
5. **Duplicates / Missing:** `8` duplicate `exchange_time_ns` / `sequence_id` entries arise from the `8` interleaved `INVALID_CYCLE` rows reusing the preceding snapshot's timestamp.
6. **Split Sizing Note:** Because `212` rows (`15%` = `31` rows) are smaller than `seq_len = 32, 64, 128`, a larger `2,044`-row Phase 4A dataset ([fpga_features_2000.parquet](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/fpga_features_2000.parquet)) was generated for multi-horizon sequence validation while leaving `fpga_features.parquet` untouched.

---

## 2. Delivered Python Modules (`fpga_quant_project/python/`)
1. [target_generator.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/target_generator.py) — Computes $r_{t,H} = (P_{t+H} - P_t) / P_t$ using valid `mid_price` only, and 3-class labels (`0=DOWN`, `1=NEUTRAL`, `2=UP`) with configurable `horizon_steps` (`H=5`) and explicit `neutral_threshold` (`0.05 bps = 5e-6`).
2. [sequence_generator.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/sequence_generator.py) — Builds causal `[t - L + 1 .. t]` windows (`L ∈ {32, 64, 128}`) across the 6 FPGA features (`obi`, `wobi`, `mid_price`, `spread`, `microprice`, `momentum`), preserving integer source arrays (`X_int`), `NaN`-masked floats (`X_raw`), and boolean masks (`X_mask`).
3. [dataset_validator.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/dataset_validator.py) — Verifies strict chronological ordering, purge/embargo gaps, zero `NaN`/`Inf` in normalized inputs, and class balance.
4. [ssm_dataset.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/ssm_dataset.py) — Chronological `70% / 15% / 15%` split with `purge = horizon_steps` (`5` steps) between splits, train-only z-score normalization, and `.npz` + JSON summary export.

---

## 3. Dataset Summary (`fpga_features_2000.parquet`, `H = 5`, `neutral = 0.05 bps`)
- **Total Rows:** `2,044` (`2,004` `feature_valid`, `40` `INVALID_CYCLE`, `2` `CROSSED_OR_LOCKED`, `1` `ZERO_VOLUME`)
- **Timestamp Coverage:** `1765000000000000000` to `1765000200400000000` (`200.4 s`)
- **Per-Feature Invalid Counts:** `obi`: `41`, `wobi`: `41`, `mid_price`: `42`, `spread`: `42`, `microprice`: `43`, `momentum`: `47`
- **Valid Feature Distributions:**
  - `obi`: mean `-0.0054`, std `0.3440`, range `[-0.8515, +0.8522]`
  - `wobi`: mean `-0.0053`, std `0.3442`, range `[-0.8516, +0.8522]`
  - `mid_price`: mean `24476.58`, std `770.83`, range `[101.00, 24504.70]`
  - `spread`: mean `0.1768`, std `0.0939`, range `[0.10, 2.00]`
  - `microprice`: mean `24488.76`, std `545.31`, range `[101.80, 24504.74]`
  - `momentum`: mean `24.42`, std `771.76`, range `[-0.80, 24399.00]`

| `seq_len` | Train (`DOWN / NEUTRAL / UP`) | Val (`DOWN / NEUTRAL / UP`) | Test (`DOWN / NEUTRAL / UP`) | Purge Gap (`idx`) |
|---:|---|---|---|---:|
| **`32`** | `1,339` (`416 / 501 / 422`) | `258` (`82 / 93 / 83`) | `251` (`112 / 89 / 50`) | `42` |
| **`64`** | `1,309` (`402 / 487 / 420`) | `228` (`68 / 84 / 76`) | `221` (`95 / 79 / 47`) | `74` |
| **`128`** | `1,247` (`389 / 450 / 408`) | `166` (`45 / 63 / 58`) | `159` (`74 / 52 / 33`) | `138` |
