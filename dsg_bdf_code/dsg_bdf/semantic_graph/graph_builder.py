# -*- coding: utf-8 -*-
"""Semantic graph construction (Section 2.2).

Organises retained semantic units into a graph: node set V (element nodes and
style nodes classified by dependency rules), adjacency matrix A fused from the
text self-attention matrix and node-feature similarity, and node feature matrix
X extracted from the semantic feature matrix E with linear mapping into the
graph embedding space.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dsg_bdf.data.text_parser import VOCAB, classify_tokens


def _classify_batch(token_ids, keep):
    """Return per-sample lists of (element_idx, style_idx) over kept positions."""
    vocab = VOCAB
    out = []
    B, m = token_ids.shape
    for b in range(B):
        words = []
        for i in range(m):
            tid = int(token_ids[b, i])
            words.append(vocab[tid - 1] if 1 <= tid <= len(vocab) else "")
        elements, styles = classify_tokens(words)
        keep_idx = [i for i in range(m) if bool(keep[b, i])]
        el = [i for i in elements if i in keep_idx]
        st = [i for i in styles if i in keep_idx]
        out.append((el, st))
    return out


class SemanticGraphBuilder(nn.Module):
    """Build node features X and adjacency matrix A from E and attention."""

    def __init__(self, d_model=64, graph_dim=64, num_heads=4, fusion=0.5):
        super().__init__()
        self.node_proj = nn.Linear(d_model, graph_dim)
        self.num_heads = num_heads
        self.fusion = fusion

    def forward(self, E, attn, keep, token_ids):
        """E: (B,m,d); attn: (B,heads,m,m); keep: (B,m) bool.

        Returns X (B,m,dg), A (B,m,m), node_mask (B,m).
        """
        B, m, _ = E.shape
        device = E.device
        X = self.node_proj(E)                       # (B, m, dg)

        # node type mask: element / style / discard
        node_mask = keep.float()
        node_type = torch.zeros(B, m, 2, device=device)
        cls = _classify_batch(token_ids, keep)
        for b in range(B):
            el, st = cls[b]
            for i in el:
                node_type[b, i, 0] = 1.0
            for i in st:
                node_type[b, i, 1] = 1.0
        # a kept node must be either element or style to remain in V
        node_mask = node_mask * (node_type.sum(dim=-1) > 0).float()

        # attention-based edge strength: row-wise mean over heads
        attn_mean = attn.mean(dim=1)                # (B, m, m)
        # feature-similarity edge strength
        Xn = F.normalize(X, dim=-1)
        sim = torch.bmm(Xn, Xn.transpose(1, 2))     # (B, m, m)
        A = self.fusion * attn_mean + (1 - self.fusion) * sim.clamp(min=0)

        # mask edges involving discarded nodes (and self-loops handled in GCN)
        valid = node_mask.unsqueeze(-1) * node_mask.unsqueeze(1)
        A = A * valid
        A = A / (A.sum(dim=-1, keepdim=True) + 1e-9)

        # node features: zero out discarded nodes
        X = X * node_mask.unsqueeze(-1)
        return X, A, node_mask, node_type
