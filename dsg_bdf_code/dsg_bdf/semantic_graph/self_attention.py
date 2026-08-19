# -*- coding: utf-8 -*-
"""Multi-head self-attention (Eq.(1)).

H = Softmax(E W_Q (E W_K)^T / sqrt(d_k)) E W_V

Returns the contextual representation H and the raw attention matrix used to
derive the per-token salience score r_i of the semantic-unit filtering stage.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Self-attention over the semantic feature matrix E."""

    def __init__(self, d_model=64, num_heads=4):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, E, mask=None):
        """E: (B, m, d) -> H: (B, m, d), attn: (B, heads, m, m)."""
        B, m, _ = E.shape
        Q = self.W_Q(E).view(B, m, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_K(E).view(B, m, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_V(E).view(B, m, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            key_mask = mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,m)
            scores = scores.masked_fill(key_mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        if mask is not None:
            attn = attn * mask.unsqueeze(1).unsqueeze(2)
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
        H = torch.matmul(attn, V)
        H = H.transpose(1, 2).contiguous().view(B, m, self.d_model)
        H = self.out_proj(H)
        return H, attn
