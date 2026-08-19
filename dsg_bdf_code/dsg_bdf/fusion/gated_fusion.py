# -*- coding: utf-8 -*-
"""Gated cross-modal semantic fusion (Eq.(4)).

u = phi( g (x) W_c c + (1 - g) (x) W_s s ),  g = sigmoid( W_g [c; s] )

The sigmoid gate derived from the concatenation of c and s controls the
contribution ratio of each modality before nonlinear activation, letting the
relative influence of text semantics and graph structure vary with input
content without a separate attention module.
"""
import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    def __init__(self, text_dim, graph_dim, latent_dim):
        super().__init__()
        self.W_c = nn.Linear(text_dim, latent_dim)
        self.W_s = nn.Linear(graph_dim, latent_dim)
        self.W_g = nn.Linear(2 * latent_dim, latent_dim)
        self.phi = nn.GELU()
        self.latent_dim = latent_dim

    def forward(self, c, s):
        """c: (B,d_k); s: (B,d_g) -> u: (B,d_u)."""
        c_proj = self.W_c(c)
        s_proj = self.W_s(s)
        gate = torch.sigmoid(self.W_g(torch.cat([c_proj, s_proj], dim=-1)))
        u = self.phi(gate * c_proj + (1 - gate) * s_proj)
        return u
