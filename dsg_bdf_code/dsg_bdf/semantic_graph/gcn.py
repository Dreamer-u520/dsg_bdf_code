# -*- coding: utf-8 -*-
"""Graph convolution propagation (Eq.(2)).

Z^(l+1) = sigma( D_hat^(-1/2) A_hat D_hat^(-1/2) Z^(l) W_g^(l) )

where A_hat = A + I is the self-connected adjacency matrix and D_hat is the
degree matrix. The adjacency matrix A is normalised by diagonal normalisation
as described in the manuscript.
"""
import torch
import torch.nn as nn


class GraphConvolutionLayer(nn.Module):
    """Single graph convolution layer with symmetric normalisation."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W_g = nn.Linear(in_dim, out_dim)

    def forward(self, Z, A, node_mask=None):
        """Z: (B,n,d_in); A: (B,n,n) non-negative; returns (B,n,d_out)."""
        A_hat = A + torch.eye(A.shape[1], device=A.device).unsqueeze(0)
        deg = A_hat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        D_inv_sqrt = deg.pow(-0.5)
        norm = D_inv_sqrt * A_hat * D_inv_sqrt.transpose(-1, -2)
        Z = torch.bmm(norm, Z)
        Z = self.W_g(Z)
        if node_mask is not None:
            Z = Z * node_mask.unsqueeze(-1)
        return Z


class GCN(nn.Module):
    """Multi-layer graph convolutional network (L layers)."""

    def __init__(self, dim=64, layers=2, activation="gelu"):
        super().__init__()
        self.layers = layers
        self.convs = nn.ModuleList(
            [GraphConvolutionLayer(dim, dim) for _ in range(layers)])
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()

    def forward(self, X, A, node_mask=None):
        Z = X
        for conv in self.convs:
            Z = self.act(conv(Z, A, node_mask))
        return Z
