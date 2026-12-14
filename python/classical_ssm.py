"""
Phase 4C: Classical Discrete-Time Linear State Space Model (PyTorch).

Implements:
    x_t = A x_{t-1} + B u_t
    y_t = C x_t     + D u_t

Where u_t is the 6-dimensional FPGA feature vector (optionally concatenated
with its 6-bit validity mask so invalid observations are never conflated with
true zero z-scores).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassicalLinearSSM(nn.Module):
    """Trainable discrete-time linear state-space model."""

    def __init__(
        self,
        feature_dim: int = 6,
        state_dim: int = 16,
        num_classes: int = 3,
        use_mask_channel: bool = True,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.state_dim = state_dim
        self.num_classes = num_classes
        self.use_mask_channel = use_mask_channel

        in_dim = feature_dim * 2 if use_mask_channel else feature_dim
        self.in_dim = in_dim

        # State transition A, input projection B
        self.A = nn.Parameter(torch.eye(state_dim) * 0.85 + torch.randn(state_dim, state_dim) * 0.02)
        self.B = nn.Linear(in_dim, state_dim, bias=False)

        # Regression readout: y_ret = C x_L + D u_L
        self.C_reg = nn.Linear(state_dim, 1, bias=True)
        self.D_reg = nn.Linear(in_dim, 1, bias=False)

        # 3-class readout: logits = C_cls x_L + D_cls u_L
        self.C_cls = nn.Linear(state_dim, num_classes, bias=True)
        self.D_cls = nn.Linear(in_dim, num_classes, bias=False)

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
            x_last: (B, state_dim) final latent state
        """
        bsz, seq_len, _ = x_seq.shape
        device = x_seq.device
        dtype = x_seq.dtype

        m = x_mask.to(dtype=dtype)
        u = torch.cat([x_seq * m, m], dim=-1) if self.use_mask_channel else (x_seq * m)

        # Stabilize spectral radius softly via tanh scaling on off-diagonal or direct matmul
        x = torch.zeros(bsz, self.state_dim, device=device, dtype=dtype)
        for t in range(seq_len):
            u_t = u[:, t, :]
            x = torch.matmul(x, self.A.t()) + self.B(u_t)

        u_last = u[:, -1, :]
        y_ret = (self.C_reg(x) + self.D_reg(u_last)).squeeze(-1)
        logits = self.C_cls(x) + self.D_cls(u_last)
        return y_ret, logits, x
