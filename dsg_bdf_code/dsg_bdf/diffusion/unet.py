# -*- coding: utf-8 -*-
"""Multi-scale UNet denoising network.

Implements the manuscript's UNet backbone (latent-space diffusion, multi-scale
feature propagation, channel cardinality and depth from configuration). The
network exposes encode/decode interfaces so that the semantic cross-attention
injection (Eq.5-6), the structural ControlNet injection (Eq.7-9) and the
bidirectional collaborative module (Eq.10-12) operate on the intermediate
feature map between the two stages, matching the paper's data flow.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float().unsqueeze(-1) * freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimeMLP(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, t):
        return self.net(t)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.shortcut = (nn.Conv2d(in_ch, out_ch, 1)
                         if in_ch != out_ch else nn.Identity())

    def forward(self, x, t_emb):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = h + self.t_proj(F.silu(t_emb)).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return self.shortcut(x) + h


class DownBlock(nn.Module):
    """ResBlock followed by a strided downsample; exposes the pre-downsample
    feature as a skip connection for the decoder."""

    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.block = ResBlock(in_ch, out_ch, t_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x, t_emb):
        x = self.block(x, t_emb)
        skip = x
        return self.down(x), skip


class UpBlock(nn.Module):
    """Transposed-convolution upsample followed by a ResBlock over the
    concatenation with the corresponding encoder skip."""

    def __init__(self, in_ch, skip_ch, out_ch, t_dim):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1)
        self.block = ResBlock(in_ch + skip_ch, out_ch, t_dim)

    def forward(self, x, skip, t_emb):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.block(x, t_emb)


class UNet(nn.Module):
    """UNet with encode/decode separation for intermediate feature injection."""

    def __init__(self, in_channels=4, channels=32, depth=3, t_dim=64,
                 latent_dim=64):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.depth = depth
        self.latent_dim = latent_dim
        self.t_emb = SinusoidalTimeEmbedding(t_dim)
        self.t_mlp = TimeMLP(t_dim, t_dim * 4)

        self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.downs = nn.ModuleList()
        in_ch = channels
        for i in range(depth):
            out_ch = channels * (2 ** i)
            self.downs.append(DownBlock(in_ch, out_ch, t_dim * 4))
            in_ch = out_ch
        # bottleneck projects to the unified latent dimension d_u
        self.bottleneck = ResBlock(in_ch, latent_dim, t_dim * 4)
        self.mid = ResBlock(latent_dim, latent_dim, t_dim * 4)
        self.post_mid = nn.Conv2d(latent_dim, in_ch, 1)

        self.ups = nn.ModuleList()
        up_in = in_ch
        for i in reversed(range(depth)):
            skip_ch = channels * (2 ** i)
            out_ch = channels * (2 ** max(i - 1, 0)) if i > 0 else channels
            self.ups.append(UpBlock(up_in, skip_ch, out_ch, t_dim * 4))
            up_in = out_ch
        self.out_norm = nn.GroupNorm(8, channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)

    def _embed(self, t):
        return self.t_mlp(self.t_emb(t))

    def encode(self, z, t):
        """Returns intermediate feature (B,d_u,h,w), skips and time embedding."""
        t_emb = self._embed(t)
        x = self.conv_in(z)
        skips = []
        for block in self.downs:
            x, skip = block(x, t_emb)
            skips.append(skip)
        x = self.bottleneck(x, t_emb)
        x = self.mid(x, t_emb)
        return x, skips, t_emb

    def decode(self, x, skips, t_emb):
        x = self.post_mid(x)
        for i, block in enumerate(self.ups):
            skip = skips[len(skips) - 1 - i]
            x = block(x, skip, t_emb)
        x = F.silu(self.out_norm(x))
        return self.conv_out(x)

    def forward(self, z, t):
        x, skips, t_emb = self.encode(z, t)
        return self.decode(x, skips, t_emb)
