# -*- coding: utf-8 -*-
"""Semantic-structure bidirectional collaborative module (Eq.10-12).

lambda = sigmoid( W_m u 1_hw^T + b_m )                  (10)
S_hat_t = lambda S_t                                    (11)
F_t^* = F_t^c + S_hat_t (x) F_t^c                       (12)

The semantic-to-structural direction produces a spatially uniform modulation
field from the global semantic vector u, scaling structural control weights
identically across all spatial positions prior to structural injection. The
structural-to-semantic direction imposes position-wise multiplicative gating
on the diffusion feature map after semantic accumulation. The two directions
are structurally asymmetric and form the closed-loop bidirectional coupling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BidirectionalModule(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.W_m = nn.Linear(latent_dim, latent_dim)
        self.b_m = nn.Parameter(torch.zeros(latent_dim))

    def modulation_field(self, u, h, w):
        """Eq.(10): lambda in R^{hw x d_u}."""
        B = u.shape[0]
        proj = self.W_m(u)                              # (B,d_u)
        ones = torch.ones(B, 1, h * w, device=u.device)
        field = proj.unsqueeze(-1) * ones               # (B,d_u,hw)
        field = field + self.b_m.view(1, -1, 1)
        lam = torch.sigmoid(field)                      # (B,d_u,hw)
        return lam.transpose(1, 2).view(B, h, w, self.W_m.out_features)

    def semantic_to_structural(self, u, S_t):
        """Eq.(11): scale structural control features by lambda."""
        B, d, h, w = S_t.shape
        lam = self.modulation_field(u, h, w)            # (B,h,w,d)
        lam = lam.permute(0, 3, 1, 2)                   # (B,d,h,w)
        S_hat = lam * S_t
        return S_hat, lam

    def structural_to_semantic(self, F_t_c, S_t):
        """Eq.(12): position-wise multiplicative gating on diffusion features."""
        gate = torch.sigmoid(S_t)
        F_star = F_t_c + gate * F_t_c
        return F_star, gate

    def forward(self, u, S_t, F_t_c):
        S_hat, lam = self.semantic_to_structural(u, S_t)
        F_star, gate = self.structural_to_semantic(F_t_c, S_t)
        return F_star, {"lambda": lam, "gate": gate, "S_hat": S_hat}
