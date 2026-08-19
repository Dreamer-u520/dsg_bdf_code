# -*- coding: utf-8 -*-
"""DSG-BDF complete model and comparison-model modes.

The proposed framework couples a graph-structured relational semantic path
with a spatial structural control path inside a latent diffusion backbone,
with an asymmetric bidirectional collaborative module. Comparison models share
the same backbone and differ only in the enabled conditional mechanisms,
matching the manuscript's unified-backbone comparison protocol.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dsg_bdf.semantic_graph.encoder import SemanticGraphEncoder
from dsg_bdf.fusion.gated_fusion import GatedFusion
from dsg_bdf.diffusion.unet import UNet
from dsg_bdf.diffusion.cross_attention import SemanticCrossAttention
from dsg_bdf.diffusion.controlnet import ControlNetBranch
from dsg_bdf.diffusion.bidirectional import BidirectionalModule
from dsg_bdf.diffusion.vgg_encoder import VGGLikeEncoder
from dsg_bdf.diffusion.scheduler import LinearNoiseScheduler

MODE_PARAMS = {
    "stable_diffusion": dict(use_semantic_graph=False, use_controlnet=False,
                             use_bidirectional=False, gligen_gate=False,
                             adapter=False, composer=False, pairwise=False),
    "controlnet": dict(use_semantic_graph=False, use_controlnet=True,
                       use_bidirectional=False, gligen_gate=False,
                       adapter=False, composer=False, pairwise=False),
    "gligen": dict(use_semantic_graph=False, use_controlnet=False,
                   use_bidirectional=False, gligen_gate=True,
                   adapter=False, composer=False, pairwise=False),
    "t2i_adapter": dict(use_semantic_graph=False, use_controlnet=False,
                        use_bidirectional=False, gligen_gate=False,
                        adapter=True, composer=False, pairwise=False),
    "composer": dict(use_semantic_graph=False, use_controlnet=False,
                     use_bidirectional=False, gligen_gate=False,
                     adapter=False, composer=True, pairwise=False),
    "fashiondiff": dict(use_semantic_graph=True, use_controlnet=False,
                        use_bidirectional=False, gligen_gate=False,
                        adapter=False, composer=False, pairwise=True),
    "patternnet": dict(use_semantic_graph=True, use_controlnet=False,
                       use_bidirectional=False, gligen_gate=False,
                       adapter=False, composer=False, pairwise=False),
    # ablation configurations (Table 3)
    "controlnet_bidir": dict(use_semantic_graph=False, use_controlnet=True,
                             use_bidirectional=True, gligen_gate=False,
                             adapter=False, composer=False, pairwise=False),
    "dsg_bidir": dict(use_semantic_graph=True, use_controlnet=False,
                      use_bidirectional=True, gligen_gate=False,
                      adapter=False, composer=False, pairwise=False),
    "dsg_controlnet": dict(use_semantic_graph=True, use_controlnet=True,
                           use_bidirectional=False, gligen_gate=False,
                           adapter=False, composer=False, pairwise=False),
    "dsg_bdf": dict(use_semantic_graph=True, use_controlnet=True,
                    use_bidirectional=True, gligen_gate=False,
                    adapter=False, composer=False, pairwise=False),
}


class DSGBDF(nn.Module):
    """Cross-modal collaborative diffusion generation framework."""

    def __init__(self, cfg, mode="dsg_bdf"):
        super().__init__()
        if mode not in MODE_PARAMS:
            raise ValueError("unknown model mode: %s" % mode)
        self.mode = mode
        params = MODE_PARAMS[mode]
        for k, v in params.items():
            setattr(self, k, v)

        d = cfg["data"]
        sg = cfg["semantic_graph"]
        fs = cfg["fusion"]
        df = cfg["diffusion"]

        self.latent_dim = fs["latent_dim"]
        self.in_channels = d["latent_channels"]

        self.semantic_encoder = SemanticGraphEncoder(cfg)
        self.gated_fusion = GatedFusion(
            text_dim=sg["clip_text_dim"], graph_dim=sg["gcn_dim"],
            latent_dim=self.latent_dim)
        self.text_proj = nn.Linear(sg["clip_text_dim"], self.latent_dim)
        self.pairwise_proj = nn.Linear(sg["gcn_dim"] + sg["clip_text_dim"],
                                       self.latent_dim)
        self.composer_proj = nn.Linear(sg["clip_text_dim"] + d["structure_channels"],
                                       self.latent_dim)

        self.unet = UNet(in_channels=self.in_channels,
                         channels=df["unet_channels"],
                         depth=df["unet_depth"],
                         latent_dim=self.latent_dim)
        self.cross_attention = SemanticCrossAttention(self.latent_dim)
        self.controlnet = ControlNetBranch(
            structure_channels=d["structure_channels"],
            channels=df["controlnet_channels"],
            latent_dim=self.latent_dim,
            depth=df["unet_depth"],
            gamma_init=df["gamma_init"])
        self.adapter = nn.Sequential(
            nn.Conv2d(d["structure_channels"], self.latent_dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.latent_dim, self.latent_dim, 3, padding=1))
        self.gate_proj = nn.Linear(self.latent_dim, self.latent_dim)
        self.bidirectional = BidirectionalModule(self.latent_dim)
        self.vgg = VGGLikeEncoder(in_channels=self.in_channels,
                                  embed_dim=sg["clip_image_dim"])

    # ------------------------------------------------------------------
    def _condition_vector(self, token_ids, text_mask, structure):
        """Compute the semantic condition vector u for this mode."""
        if self.use_semantic_graph:
            s, c, info = self.semantic_encoder(token_ids, text_mask)
            if self.pairwise:
                u = self.pairwise_proj(torch.cat([s, c], dim=-1))
            else:
                u = self.gated_fusion(c, s)
        else:
            _, c, _ = self.semantic_encoder.text_encoder(token_ids, text_mask)
            info = None
            u = self.text_proj(c)
        return u, info

    # ------------------------------------------------------------------
    def forward(self, z, t, token_ids, text_mask, structure, return_info=False):
        """Predict noise from noisy latent z with semantic/structural paths."""
        u, info_sg = self._condition_vector(token_ids, text_mask, structure)
        x_mid, skips, t_emb = self.unet.encode(z, t)     # F_t at d_u

        # semantic conditional injection (Eq.5-6)
        F_t_s, attn = self.cross_attention(x_mid, u)

        # structural conditional path (Eq.7-9) or light/merged variants
        info = {"attn": attn}
        if self.use_controlnet:
            S_t = self.controlnet(structure, target_size=x_mid.shape[-2:])
            F_t_c = self.controlnet.inject(F_t_s, S_t)
            info["S_t"] = S_t
        elif self.adapter:
            S_t = self.adapter(structure)
            if S_t.shape[-2:] != x_mid.shape[-2:]:
                S_t = F.interpolate(S_t, size=x_mid.shape[-2:],
                                    mode="bilinear", align_corners=False)
            F_t_c = F_t_s + S_t
            info["S_t"] = S_t
        elif self.composer:
            struct_global = F.adaptive_avg_pool2d(structure, 1).flatten(1)
            extra = self.composer_proj(torch.cat([u, struct_global], dim=-1))
            F_t_c = F_t_s + extra.unsqueeze(-1).unsqueeze(-1)
            info["S_t"] = struct_global
        else:
            F_t_c = F_t_s

        # GLIGEN-style gated attention localisation
        if self.gligen_gate:
            gate = torch.sigmoid(self.gate_proj(F_t_c.permute(0, 2, 3, 1)))
            F_t_c = F_t_c + (gate.permute(0, 3, 1, 2)) * F_t_c

        # bidirectional collaborative module (Eq.10-12)
        if self.use_bidirectional:
            # when no structural path exists (M5 ablation), the modulation
            # target is the semantic feature itself
            if self.use_controlnet or self.adapter:
                S_t_bi = S_t
            else:
                S_t_bi = F_t_c
            F_star, info_bd = self.bidirectional(u, S_t_bi, F_t_c)
            info.update({k: v for k, v in info_bd.items()})
        else:
            F_star = F_t_c

        eps = self.unet.decode(F_star, skips, t_emb)
        if return_info:
            info.update({"u": u})
            if info_sg is not None:
                info.update(info_sg)
            return eps, info
        return eps

    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, token_ids, text_mask, structure, scheduler, num_steps=50,
               seed=None):
        """Generate pattern latent from pure noise via DDIM sampling."""
        if seed is not None:
            torch.manual_seed(seed)
        B = token_ids.shape[0]
        h = w = structure.shape[-1]
        x_T = torch.randn(B, self.in_channels, h, w, device=structure.device)
        return scheduler.ddim_sample(self, x_T, token_ids, text_mask, structure,
                                     num_steps=num_steps)

    def make_scheduler(self, cfg):
        df = cfg["diffusion"]
        return LinearNoiseScheduler(timesteps=df["timesteps"],
                                    beta_start=df["beta_start"],
                                    beta_end=df["beta_end"])
