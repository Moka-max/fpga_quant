"""
Phase 4D Experiment 4: Adaptive Transition Stability Diagnostics.

Inspects `AdaptiveNeuralSSM` on evaluation sequences:
  A_t = diag(exp(Delta_t * Lambda)), where Lambda = -exp(A_log) < 0.
Logs mean(A_t), max(A_t), min(A_t), spectral_radius(A_t), operator_norm_2(A_t),
state_norm, and temporal variation across valid timesteps, asserting
0 < spectral_radius(A_t) < 1 on all valid timesteps and recording invalid-step counts.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from adaptive_ssm import AdaptiveNeuralSSM


def analyze_adaptive_stability(
    model: AdaptiveNeuralSSM,
    X: np.ndarray,
    M: np.ndarray,
) -> dict[str, object]:
    """Compute and assert stability invariants for AdaptiveNeuralSSM."""
    model.eval()
    tx = torch.from_numpy(X).float()
    tm = torch.from_numpy(M).float()

    with torch.no_grad():
        u = torch.cat([tx * tm, tm], dim=-1)
        z = model.input_proj(u)
        neg_lambda = -torch.exp(model.A_log).view(1, model.state_dim)
        if not bool(torch.all(neg_lambda < 0.0)):
            raise AssertionError("Stability violation: Lambda is not strictly negative.")

        dt_all = torch.clamp(F.softplus(model.dt_proj(z)), min=model.dt_min, max=model.dt_max)
        b_all = model.B_proj(z)
        v_all = torch.tanh(model.v_proj(z))
        step_valid = (tm.sum(dim=-1, keepdim=True) > 0).float()  # (N, L, 1)

        total_steps = int(step_valid.numel())
        valid_steps = int(step_valid.sum().item())
        invalid_steps = total_steps - valid_steps

        h = torch.zeros(len(tx), model.state_dim)
        a_valid_mins, a_valid_maxs, a_valid_means = [], [], []
        a_seq_trace = []
        h_norms = []

        for t in range(tx.shape[1]):
            vt = step_valid[:, t, :]
            dt_t = dt_all[:, t, :] * vt
            a_t = torch.exp(dt_t * neg_lambda)  # (N, d)

            # Check valid timesteps strictly satisfy 0 < A_t < 1
            v_mask_1d = vt.squeeze(-1) > 0.5
            if bool(torch.any(v_mask_1d)):
                a_v = a_t[v_mask_1d]
                min_v = float(a_v.min().item())
                max_v = float(a_v.max().item())
                if not (0.0 < min_v and max_v < 1.0):
                    raise AssertionError(f"Contraction violated at t={t}: min={min_v}, max={max_v}")
                a_valid_mins.append(min_v)
                a_valid_maxs.append(max_v)
                a_valid_means.append(float(a_v.mean().item()))

            a_seq_trace.append(a_t.mean(dim=-1).numpy())
            h_next = a_t * h + dt_t * (b_all[:, t, :] * v_all[:, t, :])
            h = torch.where(vt > 0, model.state_norm(h_next), h)
            h_norms.append(torch.norm(h, dim=-1).numpy())

    a_trace = np.stack(a_seq_trace, axis=1)  # (N, L)
    hn_trace = np.stack(h_norms, axis=1)     # (N, L)

    max_a = float(max(a_valid_maxs)) if a_valid_maxs else 1.0
    min_a = float(min(a_valid_mins)) if a_valid_mins else 1.0
    mean_a = float(np.mean(a_valid_means)) if a_valid_means else 1.0

    # Diagonal matrix: spectral_radius(A_t) == operator_norm_2(A_t) == max_i |A_{t,i}|
    spectral_radius = max_a
    operator_norm_2 = max_a
    if valid_steps > 0 and not (0.0 < spectral_radius < 1.0):
        raise AssertionError(f"Expected 0 < spectral_radius < 1, got {spectral_radius}")

    return {
        "total_timesteps": total_steps,
        "valid_timesteps": valid_steps,
        "invalid_timesteps": invalid_steps,
        "invalid_reason": "all_6_features_masked_invalid" if invalid_steps > 0 else "none",
        "mean_A_t": mean_a,
        "min_A_t": min_a,
        "max_A_t": max_a,
        "spectral_radius_A_t": spectral_radius,
        "operator_norm_2_A_t": operator_norm_2,
        "contraction_verified": bool(valid_steps == 0 or (0.0 < spectral_radius < 1.0)),
        "within_seq_A_t_std_mean": float(np.mean(np.std(a_trace, axis=1))),
        "state_norm_mean": float(np.mean(hn_trace)),
        "state_norm_std": float(np.std(hn_trace)),
        "state_norm_max": float(np.max(hn_trace)),
    }
