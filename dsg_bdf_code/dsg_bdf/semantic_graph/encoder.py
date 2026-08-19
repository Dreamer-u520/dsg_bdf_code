# -*- coding: utf-8 -*-
"""End-to-end semantic graph encoder (Section 2.2 pipeline).

Assembles: CLIP-style text encoding -> self-attention (Eq.1) -> salience
filtering -> graph construction (nodes V, adjacency A, features X) -> GCN
(Eq.2) -> global readout (Eq.3) -> structured semantic vector s.
"""
import torch
import torch.nn as nn

from dsg_bdf.semantic_graph.text_encoder import CLIPTextEncoder
from dsg_bdf.semantic_graph.self_attention import MultiHeadSelfAttention
from dsg_bdf.semantic_graph.token_filter import salience_scores, filter_tokens
from dsg_bdf.semantic_graph.graph_builder import SemanticGraphBuilder
from dsg_bdf.semantic_graph.gcn import GCN
from dsg_bdf.semantic_graph.readout import global_readout


class SemanticGraphEncoder(nn.Module):
    """Design-topic semantic parsing + semantic graph construction."""

    def __init__(self, cfg):
        super().__init__()
        sg = cfg["semantic_graph"]
        self.tau = sg["token_threshold"]
        self.text_encoder = CLIPTextEncoder(
            vocab_size=cfg["data"]["text_vocab_size"],
            embed_dim=sg["clip_text_dim"],
            num_heads=sg["num_heads"],
            depth=2,
            max_len=cfg["data"]["text_max_len"])
        self.self_attention = MultiHeadSelfAttention(
            d_model=sg["clip_text_dim"], num_heads=sg["num_heads"])
        self.graph_builder = SemanticGraphBuilder(
            d_model=sg["clip_text_dim"], graph_dim=sg["graph_node_dim"],
            num_heads=sg["num_heads"])
        self.gcn = GCN(dim=sg["gcn_dim"], layers=sg["gcn_layers"])
        self.graph_dim = sg["gcn_dim"]

    def forward(self, token_ids, text_mask=None):
        """Return (s, c, info) where s is the structured semantic vector."""
        E, c, _ = self.text_encoder(token_ids, text_mask)
        H, attn = self.self_attention(E, text_mask)
        r = salience_scores(attn)
        keep = filter_tokens(r, self.tau, text_mask)
        X, A, node_mask, node_type = self.graph_builder(E, attn, keep, token_ids)
        Z = self.gcn(X, A, node_mask)
        s = global_readout(Z, node_mask)
        info = {
            "E": E, "H": H, "r": r, "keep": keep, "A": A,
            "node_mask": node_mask, "node_type": node_type, "Z": Z,
        }
        return s, c, info
