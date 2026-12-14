# Phase 4D: Cross-Session Diagnostic Audit

**Audit Mode:** Strictly Read-Only (no retraining, no threshold changes, no hyperparameter tuning, no test-set edits)  
**Source Artifacts:** [phase4d_cross_session_results.json](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/phase4d_cross_session_results.json), [adaptive_preds_L32_d16_s42.npz](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/sim/predictions_cross/adaptive_preds_L32_d16_s42.npz)

---

## 1. Split & Session-Boundary Verification (Items 1–3, 16)
- **Code Inspected:** [session_dataset_loader.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/session_dataset_loader.py#L46-L115)
- **Session Assignment:**
  - **Train (`18,307` sequences) & Validation (`4,545` sequences):** Strictly from Session 1 (`2026-11-26`, `22,929` rows), separated by a `5`-step (`H=5`) purge gap.
  - **Cross-Session Test (`21,019` sequences):** Strictly from Session 2 (`2026-11-27`, `21,055` rows).
- **Boundary Isolation:** `verify_session_separation()` checks monotonic `exchange_time_ns`, `0` overlapping timestamps, and `max(t_s1) < min(t_s2)`. `generate_targets()` and `build_causal_sequences()` run independently per split/session, so **zero** sequences or target horizons cross the overnight boundary.
- **Normalization Leakage Check:** `fit_train_scaler(df_tr_raw)` fits `mean` and `std` **exclusively** on Session 1 Train valid rows (`0` validation/test leakage).

---

## 2. Label Encoding, Heads, Argmax & Confusion Matrix Verification (Items 4–7)
- **Target Encoding ([target_generator.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/target_generator.py#L36-L41)):** `0 = DOWN` ($r < -5\times 10^{-6}$), `1 = NEUTRAL` ($|r| \le 5\times 10^{-6}$), `2 = UP` ($r > 5\times 10^{-6}$).
- **Heads & Decoding:**
  - `LogisticRegression` ([evaluate_classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/evaluate_classical_ssm.py#L77-L78)): `cls.predict(feat)` outputs class indices `{0, 1, 2}`.
  - `ClassicalLinearSSM` ([classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/classical_ssm.py#L46-L47)) & `AdaptiveNeuralSSM` ([adaptive_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/adaptive_ssm.py#L69-L70)): independent 3-logit classification heads decoded via `torch.argmax(logits, dim=-1)`.
- **Confusion Matrix Ordering ([evaluate_classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/evaluate_classical_ssm.py#L44)):** `confusion_matrix(y_true_lbl, y_pred_lbl, labels=[0, 1, 2])` → **Rows = Actual `[DOWN, NEUTRAL, UP]`**, **Columns = Predicted `[DOWN, NEUTRAL, UP]`**.

---

## 3. Actual vs. Predicted Class Counts (Items 8–9)

| Split | Actual `[DOWN, NEUTRAL, UP]` | Zero-Return Pred | Ridge+LogReg Pred | ClassicalSSM Pred | AdaptiveSSM Pred |
|---|---|---|---|---|---|
| **Train (`18,307`)** | `[7934, 2260, 8113]` | `[0, 18307, 0]` | `[8327, 0, 9980]` | `[7582, 0, 10725]` | `[7062, 0, 11245]` |
| **Val (`4,545`)** | `[1750, 863, 1932]` | `[0, 4545, 0]` | `[2580, 0, 1965]` | `[1850, 0, 2695]` | `[1480, 0, 3065]` |
| **Test (`21,019`)** | `[9566, 2936, 8517]` | `[0, 21019, 0]` | `[13216, 0, 7803]` | `[8517, 0, 12502]` | `[8318, 0, 12701]` |

---

## 4. Root Causes Identified (Items 10–17)

1. **Why All 3 Trained Models Predict `0` `NEUTRAL` Samples (Items 10–11):**
   - `NEUTRAL` is a **`12.3%` minority class** (`2,260 / 18,307`) sandwiched between `43.3%` `DOWN` and `44.3%` `UP`.
   - `LogReg` (`class_weight=None`), `ClassicalLinearSSM` (`nn.CrossEntropyLoss()`), and `AdaptiveNeuralSSM` (`nn.CrossEntropyLoss()`) all use **unweighted** cross-entropy/multinomial loss. Thus $P(\text{NEUTRAL}\mid x)$ rarely exceeds $\max(P(\text{DOWN}\mid x), P(\text{UP}\mid x))$, so `argmax` never selects class `1`.
   - Note also: the classification heads are **independent** of the regression heads (they are not derived by thresholding $\hat{y}_{\text{ret}}$ at $\pm 5\times 10^{-6}$).

2. **Why Zero-Return `DirAcc` Is `0.0000` (Items 12–13):**
   - In [evaluate_classical_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/evaluate_classical_ssm.py#L31-L34):
     ```python
     nz = y_true != 0.0
     dir_acc = float(np.mean(np.sign(y_pred[nz]) == np.sign(y_true[nz])))
     ```
   - `np.sign(0.0) == 0.0`, while `np.sign(y_true[nz])` is `±1.0`, so `0.0 == ±1.0` is always `False`. This penalizes zero predictions as `0%` directional accuracy rather than separating non-zero sign accuracy from prediction coverage.

3. **Regression vs. Classification Independence & Target Parity (Items 14–15):**
   - Confirmed: regression (`pred_ret`) and classification (`argmax(logits)`) are evaluated independently, and all 4 models receive identical `y_train_ret`, `y_val_ret`, `y_test_ret`, and `y_*_lbl` arrays.

4. **Verification of Adaptive SSM Test $R^2 = -0.0453$ (Item 17):**
   - **Calculation Verified Exact:** Manual check on `adaptive_preds_L32_d16_s42.npz` (`n = 21,019`) gives $SS_{\text{res}} = 2.009387\times 10^{-4}$, $SS_{\text{tot}} = 1.922252\times 10^{-4}$, **$R^2 = -0.045329$**.
   - **Root Cause of Negative $R^2$:** `y_test_ret` has mean `-2.23e-06` (`std = 9.56e-05`), whereas `pred_test_ret` has a systematic positive bias of **`+2.03e-05`** (`std = 2.20e-05`). Why? `AdaptiveNeuralSSM` ingests z-scored **`mid_price`** and **`microprice`** as **raw price levels** into nonlinear `LayerNorm`/`SiLU`/`dt_proj` layers; because Session 2's mean price (`25,822.14`) is `-167.83` points (`~ -2.5σ`) below Session 1's mean (`25,989.97`), the out-of-distribution price-level shift biases the nonlinear state and regression head!

---

## 5. GO / NO-GO Recommendation
- **Architecture / Feature Stationarity Fix:** **`GO` for next controlled experiment** — replace raw price levels (`mid_price`, `microprice`) in the model input with **stationary relative microstructure features** (e.g., `microprice - mid_price` in bps, `spread / mid_price` in bps, `momentum / mid_price` in bps, `obi`, `wobi`), add `class_weight` for `NEUTRAL`, and separate `dir_acc` into `nonzero_dir_acc` + `coverage` + `3-class accuracy`.
- **Cross-Session Generalization / Model Claims:** **`NO-GO`** — `AdaptiveNeuralSSM` did not beat `ClassicalLinearSSM` (`R² = -0.0453` vs `+0.0002`, `DirAcc = 51.16%` vs `52.97%`) on `2026-11-27`, and `2` sessions remain insufficient for generalization claims.
