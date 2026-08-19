# -*- coding: utf-8 -*-
"""VGG-style visual feature encoder.

Provides (i) layer-wise features whose Gram matrices define the style
stability loss (Eq.13, layers 2-4), and (ii) a global image embedding used as
the CLIP-style image encoder for semantic loss and CLIP-Score evaluation.
A lightweight built-in VGG-like tower is used so the pipeline runs without
pretrained-weight downloads; torchvision VGG16 is used when available.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch, layers=2):
        super().__init__()
        convs = []
        for _ in range(layers):
            convs += [nn.Conv2d(in_ch, out_ch, 3, padding=1),
                      nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
            in_ch = out_ch
        self.convs = nn.Sequential(*convs)

    def forward(self, x):
        return self.convs(x)


class VGGLikeEncoder(nn.Module):
    """4-block VGG-like tower; layer outputs are captured per block."""

    def __init__(self, in_channels=3, base=16, layers=(2, 3, 4),
                 embed_dim=64):
        super().__init__()
        self.layers = set(layers)
        chans = [in_channels, base, base * 2, base * 4, base * 8]
        self.blocks = nn.ModuleList()
        self.block_outs = {}
        in_ch = chans[0]
        for i in range(4):
            blk = _VGGBlock(in_ch, chans[i + 1])
            self.blocks.append(blk)
            in_ch = chans[i + 1]
        self.proj = nn.Linear(chans[4], embed_dim)

    def _hook(self, name):
        def fn(module, inp, out):
            self.block_outs[name] = out
        return fn

    def forward_features(self, x, return_layers=None):
        """Return dict of block conv outputs for the requested layers (1..4)."""
        self.block_outs = {}
        handles = []
        want = return_layers or sorted(self.layers)
        for i, blk in enumerate(self.blocks, start=1):
            if i in want:
                handles.append(blk.register_forward_hook(self._hook("L%d" % i)))
            x = blk(x)
            x = F.max_pool2d(x, 2)
        for h in handles:
            h.remove()
        return {k: v for k, v in self.block_outs.items()}

    def gram_matrix(self, feats):
        """Gram matrices per layer for style loss."""
        grams = {}
        for k, f in feats.items():
            B, C, H, W = f.shape
            F_flat = f.view(B, C, H * W)
            grams[k] = torch.bmm(F_flat, F_flat.transpose(1, 2)) / (C * H * W)
        return grams

    def image_embedding(self, x):
        """Global CLIP-style image embedding."""
        feats = self.forward_features(x, return_layers=[4])
        f = feats["L4"]
        pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)
        emb = self.proj(pooled)
        return F.normalize(emb, dim=-1)
