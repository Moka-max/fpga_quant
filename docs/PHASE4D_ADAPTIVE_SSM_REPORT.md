# Phase 4D: Adaptive Neural State Space Model Specification & Report

**Status:** **IMPLEMENTED — AWAITING MODEL INSPECTION BEFORE TRAINING**  
**Dataset Target:** Real recorded `NIFTY29DEC26F` (`2026-11-26`, `22,929` snapshots) in `sim/ssm_datasets/`  
**Execution Note:** Inference runs in Python/PyTorch (no physical FPGA acceleration claimed for the Neural SSM).

---

## 1. Delivered Files (`fpga_quant_project/python/`)
1. [adaptive_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/adaptive_ssm.py) — `AdaptiveNeuralSSM` PyTorch module.
2. [adaptive_ssm_config.yaml](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/adaptive_ssm_config.yaml) — Hyperparameter & sweep configuration (`L ∈ {32, 64, 128}`, `d ∈ {16, 32, 64}`, `seeds = [42, 101, 202]`, `dropout = 0.10`).
3. [evaluate_adaptive_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/evaluate_adaptive_ssm.py) — Reuses Phase 4C metrics and adds volatility-regime breakdown (`LOW_VOL` / `NORMAL_VOL` / `HIGH_VOL`), chronological test slices, inference latency, throughput, parameter count, and memory footprint.
4. [train_adaptive_ssm.py](file:///c:/Users/Mokau/Desktop/quant/fpga_quant_project/python/train_adaptive_ssm.py) — Deterministic trainer supporting `--smoke` (`L=32, d=16, seed=42`) before full sweep.

---

## 2. Mathematical Architecture & Stability Mechanism

### Input-Dependent State Equations
Given the 12-dimensional mask-aware input $u_t = [x_{\text{norm}, t} \odot m_t,\; m_t] \in \mathbb{R}^{12}$:

1. **Input Projection:** $z_t = \text{Dropout}(\text{SiLU}(\text{LayerNorm}(W_{\text{in}} u_t))) \in \mathbb{R}^{p}$
2. **Strictly Negative Continuous Decay:** $\Lambda = -\exp(A_{\log}) < 0$ (multi-scale initialization in $[0.05, 1.5]$)
3. **Bounded Adaptive Step Size:**
   $$\Delta_t = \text{clamp}(\text{softplus}(W_\Delta z_t + b_\Delta),\; \Delta_{\min},\; \Delta_{\max}) \cdot \mathbb{I}[\Sigma m_t > 0]$$
4. **Contractive State Transition:**
   $$A_t = \exp(\Delta_t \odot \Lambda) \in (0, 1]^d$$
   - Because $\Lambda < 0$ and $\Delta_t \ge 0$, every mode satisfies $0 < A_{t,i} \le 1$ unconditionally—preventing exploding hidden states over $L = 32, 64, 128$.
   - When all 6 features at timestep $t$ are invalid ($\Sigma m_t = 0$), $\Delta_t = 0 \implies A_t = 1$, cleanly holding $h_t = h_{t-1}$.
5. **State Update & Readout:**
   $$h_t = \text{LayerNorm}\big(A_t \odot h_{t-1} + \Delta_t \odot B_t(z_t) \odot \tanh(W_v z_t)\big)$$
   $$\hat{y}_{\text{ret}} = W_{\text{reg}}(C_t(z_t) \odot h_L) + D_{\text{reg}} u_L, \qquad \text{logits} = W_{\text{cls}}(C_t(z_t) \odot h_L) + D_{\text{cls}} u_L$$

---

## 3. Next Commands (Run After Inspecting Model)
1. **Small Smoke Experiment (`L=32, d=16, seed=42`):**
   ```powershell
   .venv\Scripts\python fpga_quant_project\python\train_adaptive_ssm.py --smoke
   ```
2. **Full Sweep (`L ∈ {32, 64, 128} × d ∈ {16, 32, 64} × 3 seeds`):**
   ```powershell
   .venv\Scripts\python fpga_quant_project\python\train_adaptive_ssm.py
   ```
