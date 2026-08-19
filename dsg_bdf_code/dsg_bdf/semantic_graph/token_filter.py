# -*- coding: utf-8 -*-
"""Semantic-unit filtering by attention salience.

Implements the manuscript's token-retention criterion: the attention response
intensity r_i of token position i is the row-wise mean of the self-attention
matrix across all heads; a token is retained when r_i >= tau. tau is a fixed
hyperparameter (default 0.25) selected by grid search on the validation split
using CLIP-Score as the criterion.
"""
import torch


def salience_scores(attn):
    """Row-wise mean attention intensity per token.

    attn: (B, heads, m, m) -> r: (B, m)
    """
    return attn.mean(dim=1).mean(dim=-2)


def filter_tokens(r, tau=0.25, mask=None):
    """Return a boolean keep-mask of shape (B, m).

    A position is retained when its salience score r_i >= tau and it is a
    valid token (mask == 1).
    """
    keep = r >= tau
    if mask is not None:
        keep = keep & (mask > 0)
    return keep
