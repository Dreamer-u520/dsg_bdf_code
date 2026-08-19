# -*- coding: utf-8 -*-
"""Global aggregation readout (Eq.(3)).

s = (1/n) sum_i Z_i^(L)

Mean pooling over the node representations of the final graph-convolution
layer produces the structured semantic vector s of the semantic graph. Node
importance is already encoded in the edge weights of A, so the readout is a
parameter-free global mean as stated in the manuscript.
"""
import torch


def global_readout(Z, node_mask=None):
    """Z: (B,n,dg) -> s: (B,dg)."""
    if node_mask is None:
        return Z.mean(dim=1)
    denom = node_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    s = (Z * node_mask.unsqueeze(-1)).sum(dim=1) / denom
    return s
