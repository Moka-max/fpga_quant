"""
Phase 4D: Adaptive (Input-Dependent) Neural State Space Model (PyTorch).

Implements a numerically stable, selective discrete-time state-space model:
    Lambda = -exp(A_log) < 0                          (strictly negative decay rates)
    Delta_t = clamp(softplus(W_dt(z_t)), dt_min, dt_max)
    A_t = exp(Delta_t * Lambda) in (0, 1)^d           (contractive at every step)
    B_t = W_B(z_t),  v_t = W_v(z_t)
    h_t = LayerNorm(A_t * h_{t-1} + Delta_t * B_t * v_t)
    y_t = head(C_t(z_t) * h_t) + D_t(u_t)

When all 6 features at timestep t are invalid (mask_sum == 0), Delta_t is
gated to 0 so h_t = h_{t-1} without corrupting the latent market state.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveNeuralSSM(nn.Module):
    """Input-dependent selective state-space model for FPGA microstructure features."""

    def __init__(
        self,
        feature_dim: int = 6,
        state_dim: int = 32,
        proj_dim: int = 32,
        num_classes: int = 3,
        dropout: float = 0.10,
        dt_min: float = 1e-4,
        dt_max: float = 2.0,
        use_state_norm: bool = True,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.state_dim = state_dim
        self.proj_dim = proj_dim
        self.num_classes = num_classes
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.use_state_norm = use_state_norm

        # 6 normalized features + 6 validity mask bits
        self.in_dim = feature_dim * 2

        self.input_proj = nn.Sequential(
            nn.Linear(self.in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Continuous-time negative diagonal log-decay: Lambda = -exp(A_log) < 0
        # Initialized across multi-scale decay rates (fast to slow memory)
        init_rates = torch.linspace(0.05, 1.5, state_dim)
        self.A_log = nn.Parameter(torch.log(init_rates))

        # Input-dependent parameter generators: Delta_t, B_t, v_t, C_t
        self.dt_proj = nn.Linear(proj_dim, state_dim)
        self.B_proj = nn.Linear(proj_dim, state_dim, bias=False)
        self.v_proj = nn.Linear(proj_dim, state_dim, bias=True)
        self.C_proj = nn.Linear(proj_dim, state_dim, bias=True)

        self.state_norm = nn.LayerNorm(state_dim) if use_state_norm else nn.Identity()
        self.out_drop = nn.Dropout(dropout)

        # Dual heads: regression + 3-class classification + direct feedthrough D
        self.head_reg = nn.Linear(state_dim, 1, bias=True)
        self.D_reg = nn.Linear(self.in_dim, 1, bias=False)

        self.head_cls = nn.Linear(state_dim, num_classes, bias=True)
        self.D_cls = nn.Linear(self.in_dim, num_classes, bias=False)

    def forward(
        self,
        x_seq: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_seq:  (B, L, 6) normalized features (0.0 where masked)
            x_mask: (B, L, 6) boolean/float validity mask
        Returns:
            y_ret:  (B,) predicted scaled return
            logits: (B, 3) 3-class logits (DOWN, NEUTRAL, UP)
            h_last: (B, state_dim) final latent state
        """
        bsz, seq_len, _ = x_seq.shape
        device = x_seq.device
        dtype = x_seq.dtype

        m = x_mask.to(dtype=dtype)
        u = torch.cat([x_seq * m, m], dim=-1)  # (B, L, 12)
        z = self.input_proj(u)                 # (B, L, proj_dim)

        # Strictly negative continuous decay rates -> contractive A_t in (0, 1)
        neg_lambda = -torch.exp(self.A_log).view(1, self.state_dim)

        # Precompute input-dependent projections across sequence
        dt_all = torch.clamp(F.softplus(self.dt_proj(z)), min=self.dt_min, max=self.dt_max)
        b_all = self.B_proj(z)
        v_all = torch.tanh(self.v_proj(z))
        c_all = torch.sigmoid(self.C_proj(z))

        # Gate dt to 0 if entire timestep has no valid features
        step_has_valid = (m.sum(dim=-1, keepdim=True) > 0).to(dtype=dtype)  # (B, L, 1)

        h = torch.zeros(bsz, self.state_dim, device=device, dtype=dtype)
        for t in range(seq_len):
            valid_t = step_has_valid[:, t, :]              # (B, 1)
            dt_t = dt_all[:, t, :] * valid_t                # (B, d)
            a_t = torch.exp(dt_t * neg_lambda)              # (B, d), 1.0 when valid_t==0
            b_t = b_all[:, t, :]
            v_t = v_all[:, t, :]

            h_next = a_t * h + dt_t * (b_t * v_t)
            h = torch.where(valid_t > 0, self.state_norm(h_next), h)

        c_last = c_all[:, -1, :]
        readout = self.out_drop(c_last * h)
        u_last = u[:, -1, :]

        y_ret = (self.head_reg(readout) + self.D_reg(u_last)).squeeze(-1)
        logits = self.head_cls(readout) + self.D_cls(u_last)
        return y_ret, logits, h
