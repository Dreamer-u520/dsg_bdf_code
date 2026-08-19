# -*- coding: utf-8 -*-
"""ControlNet structural control path (Eq.7-9).

G^(l+1) = psi( Conv( G^(l) W_c^(l) ) )                  (7)
S_t = psi( G^(L) W_s^g )                                 (8)
F_t^c = F_t^s + gamma S_t                                (9)

The structural condition map C is convolutionally encoded by the ControlNet
branch into a multi-scale structural representation; the encoded structural
feature is projected onto the diffusion feature dimension and injected in
residual form. gamma is a learnable scalar initialised to 1.0 and constrained
by the structure-preservation objective.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ControlNetBranch(nn.Module):
    def __init__(self, structure_channels=3, channels=32, latent_dim=64,
                 depth=3, gamma_init=1.0):
        super().__init__()
        self.conv_in = nn.Conv2d(structure_channels, channels, 3, padding=1)
        self.blocks = nn.ModuleList()
        in_ch = channels
        for i in range(depth):
            out_ch = channels * (2 ** i)
            self.blocks.append(nn.Sequential(
                nn.GroupNorm(8, in_ch), nn.SiLU(),
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.GroupNorm(8, out_ch), nn.SiLU(),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.MaxPool2d(2) if i < depth - 1 else nn.Identity()))
            in_ch = out_ch
        self.proj = nn.Conv2d(in_ch, latent_dim, 1)      # W_s^g
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, C, target_size=None):
        """C: (B,3,h,w) -> S_t: (B,d_u,h',w') sized to target_size."""
        x = self.conv_in(C)
        for block in self.blocks:
            x = block(x)
        S_t = F.silu(self.proj(x))
        if target_size is not None and S_t.shape[-2:] != target_size:
            S_t = F.interpolate(S_t, size=target_size, mode="bilinear",
                                align_corners=False)
        return S_t

    def inject(self, F_t_s, S_t):
        """Eq.(9): residual modulation with learnable strength gamma."""
        return F_t_s + self.gamma * S_t
