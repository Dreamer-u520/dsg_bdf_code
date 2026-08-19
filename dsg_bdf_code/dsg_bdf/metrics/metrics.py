# -*- coding: utf-8 -*-
"""Evaluation metrics (Section 3.3 and Section 4).

CLIP-Score   : cosine similarity between generated-image and text embeddings
DINO-Sim.    : visual-feature cosine similarity between generated and reference
FID          : Frechet distance between generated and reference feature
               distributions
R-Precision  : text-to-image retrieval hit rate
SCI          : Dice coefficient between edge response and structural map
SSS          : coefficient-of-variation-based style stability over repeated
               generations

All metrics are computed from model outputs (generated latents, predicted
noise, intermediate features) and ground-truth references. Encoders follow the
manuscript: CLIP-style image/text tower for semantic similarity, VGG-style
features for distribution and style statistics, Sobel edge response standing
in for the Canny operator of the SCI definition.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats, linalg

from dsg_bdf.losses.joint_loss import SobelEdge


def _latent_to_image(x):
    """Map a 4-channel latent to a 3-channel visual representation."""
    return x[:, :3]


class MetricComputer:
    def __init__(self, model, device, cfg):
        self.model = model
        self.device = device
        self.cfg = cfg
        self.edge = SobelEdge().to(device)

    # ------------------------------------------------------------- encoders
    def text_embedding(self, token_ids, text_mask):
        with torch.no_grad():
            _, c, _ = self.model.semantic_encoder.text_encoder(token_ids, text_mask)
        return F.normalize(c, dim=-1)

    def image_embedding(self, x):
        with torch.no_grad():
            emb = self.model.vgg.image_embedding(x)
        return F.normalize(emb, dim=-1)

    def visual_features(self, x):
        with torch.no_grad():
            feats = self.model.vgg.forward_features(x, return_layers=[4])
        return F.adaptive_avg_pool2d(feats["L4"], 1).flatten(1)

    # ------------------------------------------------------------- metrics
    def clip_score(self, gen_images, token_ids, text_mask):
        """Mean cosine similarity of image-text pairs (higher is better)."""
        e_img = self.image_embedding(gen_images)
        e_txt = self.text_embedding(token_ids, text_mask)
        sims = (e_img * e_txt).sum(dim=-1)
        return float(sims.mean().cpu())

    def dino_similarity(self, gen_images, ref_images):
        """Feature-space similarity to reference (higher is better)."""
        fg = self.visual_features(gen_images)
        fr = self.visual_features(ref_images)
        sims = F.cosine_similarity(fg, fr, dim=-1)
        return float(sims.mean().cpu())

    def fid(self, gen_images, ref_images):
        """Frechet distance between feature distributions (lower is better)."""
        fg = self.visual_features(gen_images).cpu().numpy()
        fr = self.visual_features(ref_images).cpu().numpy()
        mu1, mu2 = fg.mean(0), fr.mean(0)
        s1, s2 = np.cov(fg, rowvar=False) + 1e-6 * np.eye(fg.shape[1]), \
                 np.cov(fr, rowvar=False) + 1e-6 * np.eye(fr.shape[1])
        diff = mu1 - mu2
        covmean = linalg.sqrtm(s1 @ s2)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid = float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))
        return fid

    def r_precision(self, gen_images, token_ids, text_mask):
        """Retrieval hit rate: nearest text among batch candidates."""
        e_img = self.image_embedding(gen_images)          # (B,d)
        e_txt = self.text_embedding(token_ids, text_mask)  # (B,d)
        sim = e_img @ e_txt.t()                            # (B,B)
        top = sim.argmax(dim=1)
        hits = (top == torch.arange(sim.shape[0], device=sim.device)).float().mean()
        return float(hits.cpu())

    def sci(self, gen_image, structure):
        """Dice coefficient between edge response and structural map (Eq.SCI)."""
        edge = self.edge(gen_image)                        # (B,1,h,w)
        ref = structure[:, :1]
        edge = F.interpolate(edge, size=ref.shape[-2:], mode="bilinear",
                             align_corners=False)
        E_p = edge.flatten(1)
        C_p = (ref > 0.5).float().flatten(1)
        inter = 2 * (E_p * C_p).sum(dim=1)
        denom = E_p.sum(dim=1) + C_p.sum(dim=1) + 1e-6
        return float((inter / denom).mean().cpu())

    def sss(self, gen_stack):
        """Style stability score over repeated generations.

        gen_stack: (repeats, B, 4, h, w) generated under identical inputs with
        different noise initialisations.
        """
        feats = []
        with torch.no_grad():
            for i in range(gen_stack.shape[0]):
                feats.append(self.visual_features(gen_stack[i]))
        feats = torch.stack(feats, dim=0).cpu().numpy()   # (R, N, d)
        var_j = feats.var(axis=0)                          # (N, d)
        mu_j = np.abs(feats.mean(axis=0)) + 1e-6
        eps = 1e-6
        d = feats.shape[2]
        scores = 1.0 - (var_j / (mu_j + eps)).mean(axis=1)
        return float(np.mean(scores))

    # ------------------------------------------------------------- statistics
    @staticmethod
    def paired_ttest(a, b):
        stat, p = stats.ttest_rel(a, b)
        return float(stat), float(p)

    @staticmethod
    def wilcoxon(a, b):
        stat, p = stats.wilcoxon(a, b)
        return float(stat), float(p)
