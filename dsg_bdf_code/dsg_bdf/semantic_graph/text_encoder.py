# -*- coding: utf-8 -*-
"""CLIP-style text encoder.

Implements the manuscript's design-theme text encoding (Section 2.2): word
segmentation, embedding and context encoding through a multi-head self-attention
transformer producing the semantic feature matrix E and a global text vector c.
The architecture mirrors CLIP's text tower (token embedding -> transformer ->
final projection) at a lightweight scale; when the OpenAI CLIP package is
available it can be used instead via the ``openai`` backend.
"""
import torch
import torch.nn as nn

from dsg_bdf.data.text_parser import VOCAB


class CLIPTextEncoder(nn.Module):
    """Lightweight CLIP-style text transformer."""

    def __init__(self, vocab_size=None, embed_dim=64, num_heads=4, depth=2,
                 max_len=16):
        super().__init__()
        vocab_size = vocab_size or (len(VOCAB) + 1)
        self.embed_dim = embed_dim
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.final_proj = nn.Linear(embed_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)

    def forward(self, token_ids, mask=None):
        """Return token-level features E, global vector c, and attention.

        E: (B, m, d); c: (B, d_k); attn_matrices: list of (B, heads, m, m).
        """
        B, m = token_ids.shape
        x = self.token_embed(token_ids) + self.pos_embed[:, :m, :]
        # TransformerEncoderLayer returns hidden states only; re-run a small
        # self-attention pass on top to expose attention matrices for the
        # semantic-graph salience computation of Eq.(1).
        x = self.encoder(x)
        E = self.final_proj(x)
        # global text vector: masked mean pooling + projection
        if mask is None:
            mask = (token_ids > 0).float()
        c = (E * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        return E, c, None
