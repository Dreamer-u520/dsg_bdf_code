# -*- coding: utf-8 -*-
"""Semantic cross-attention injection (Eq.5-6).

A = Softmax( F_t W_f (u W_u)^T / sqrt(d_u) )          (5)
F_t^s = F_t + A u^T                                    (6)

The fused semantic condition vector u is injected into the diffusion feature
map through cross-attention; the outer product A u^T is spatially consistent
with the reshaped feature map and redistributes feature response along the
spatial dimension.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticCrossAttention(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.W_f = nn.Linear(latent_dim, latent_dim)
        self.W_u = nn.Linear(latent_dim, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, F_t, u):
        """F_t: (B,d_u,h,w); u: (B,d_u) -> F_t^s: (B,d_u,h,w), A: (B,hw,1)."""
        B, d, h, w = F_t.shape
        F_flat = F_t.flatten(2).transpose(1, 2)        # (B,hw,d)
        q = self.W_f(F_flat)                            # (B,hw,d)
        k = self.W_u(u).unsqueeze(1)                    # (B,1,d)
        scores = torch.bmm(q, k.transpose(-2, -1)) / (self.latent_dim ** 0.5)
        A = F.softmax(scores, dim=1)                    # (B,hw,1)
        # outer product A u^T in (B, hw, d_u)
        inject = A * u.unsqueeze(1)                     # (B,hw,d)
        F_new = F_flat + inject
        F_new = F_new.transpose(1, 2).view(B, d, h, w)
        return F_new, A
