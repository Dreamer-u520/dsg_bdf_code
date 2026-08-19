# -*- coding: utf-8 -*-
"""Joint optimisation loss (Eq.13).

L = alpha L_sem + beta L_str + delta L_sty

L_sem = || f_CLIP(x_hat) - f_CLIP(x) ||_2^2
L_str = || E(x_hat) - C ||_2^2
L_sty = sum_l || G^l(x_hat) - G^l(x) ||_F

f_CLIP denotes the CLIP-style image encoder, E denotes a differentiable edge
response operator (Sobel gradient magnitude standing in for the Canny detector
so that the structure objective is trainable), and G^l are Gram matrices of
VGG-16 layer features. The image encoders are frozen during training; only the
semantic graph encoder, fusion layer, bidirectional module and ControlNet
branch are updated by backpropagation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelEdge(nn.Module):
    """Differentiable edge response approximating the Canny operator."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0],
                                [-2.0, 0.0, 2.0],
                                [-1.0, 0.0, 1.0]])
        sobel_y = sobel_x.t()
        self.register_buffer("kx", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("ky", sobel_y.view(1, 1, 3, 3))

    def forward(self, img):
        gray = img.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.kx, padding=1)
        gy = F.conv2d(gray, self.ky, padding=1)
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        return mag / (mag.max() + 1e-6)


class JointLoss(nn.Module):
    def __init__(self, cfg, vgg, edge=None):
        super().__init__()
        tr = cfg["training"]
        self.alpha = tr["loss_alpha"]
        self.beta = tr["loss_beta"]
        self.delta = tr["loss_delta"]
        self.vgg_layers = tr["vgg_layers"]
        self.vgg = vgg
        self.edge = edge if edge is not None else SobelEdge()
        for p in self.vgg.parameters():
            p.requires_grad_(False)

    def forward(self, x0_pred, x_ref, structure):
        """x0_pred: predicted clean latent; x_ref: reference latent."""
        feats_pred = self.vgg.forward_features(x0_pred, return_layers=self.vgg_layers)
        feats_ref = self.vgg.forward_features(x_ref, return_layers=self.vgg_layers)

        # semantic consistency: CLIP-style image embedding MSE
        emb_p = self.vgg.image_embedding(x0_pred)
        emb_r = self.vgg.image_embedding(x_ref)
        L_sem = F.mse_loss(emb_p, emb_r)

        # structure preservation: edge response vs structural condition map
        edge_map = self.edge(x0_pred)
        struct_ref = structure.mean(dim=1, keepdim=True)
        struct_ref = F.interpolate(struct_ref, size=edge_map.shape[-2:],
                                   mode="bilinear", align_corners=False)
        L_str = F.mse_loss(edge_map, struct_ref)

        # style stability: Gram matrix distances on VGG layers
        grams_p = self.vgg.gram_matrix(feats_pred)
        grams_r = self.vgg.gram_matrix(feats_ref)
        L_sty = torch.tensor(0.0, device=x0_pred.device)
        for k in grams_p:
            L_sty = L_sty + F.mse_loss(grams_p[k], grams_r[k])

        L = self.alpha * L_sem + self.beta * L_str + self.delta * L_sty
        return L, {"L_sem": L_sem.detach(), "L_str": L_str.detach(),
                   "L_sty": L_sty.detach(), "L": L.detach()}
