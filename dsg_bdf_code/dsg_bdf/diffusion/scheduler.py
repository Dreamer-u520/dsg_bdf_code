# -*- coding: utf-8 -*-
"""Noise scheduler (linear schedule 1e-4 -> 0.02 over 1000 steps).

Implements the manuscript's linear noise scheduling: smooth noise injection in
early stages and enhanced denoising stability in later stages. Provides
q_sample for training-time corruption and a DDIM sampler for efficient
inference with a configurable number of steps.
"""
import numpy as np
import torch


class LinearNoiseScheduler:
    def __init__(self, timesteps=1000, beta_start=1.0e-4, beta_end=0.02):
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

    def q_sample(self, x0, t, noise=None):
        """Corrupt x0 to x_t: sqrt(alpha_bar_t) x0 + sqrt(1-alpha_bar_t) eps."""
        noise = torch.randn_like(x0) if noise is None else noise
        a_bar = self.alpha_bar[t].view(-1, 1, 1, 1)
        x_t = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise
        return x_t, noise

    def sample_timesteps(self, batch_size, device, max_step=None):
        max_step = max_step or self.timesteps
        return torch.randint(0, max_step, (batch_size,), device=device)

    @torch.no_grad()
    def ddim_sample(self, model, x_T, token_ids, text_mask, structure,
                    num_steps=50, eta=0.0):
        """DDIM-style iterative denoising from pure noise."""
        device = x_T.device
        step_list = np.linspace(0, self.timesteps - 1, num_steps).astype(int)
        step_list = np.unique(step_list)[::-1]
        x = x_T
        for i, t in enumerate(step_list):
            t_tensor = torch.full((x.shape[0],), int(t), device=device, dtype=torch.long)
            eps_pred = model(x, t_tensor, token_ids, text_mask, structure)
            a_bar_t = self.alpha_bar[t].to(device)
            if i + 1 < len(step_list):
                t_next = step_list[i + 1]
                a_bar_next = self.alpha_bar[t_next].to(device)
            else:
                a_bar_next = torch.ones_like(a_bar_t)
            sqrt_a = torch.sqrt(a_bar_t).view(-1, 1, 1, 1)
            sqrt_1a = torch.sqrt(1 - a_bar_t).view(-1, 1, 1, 1)
            sqrt_an = torch.sqrt(a_bar_next).view(-1, 1, 1, 1)
            x0_pred = (x - sqrt_1a * eps_pred) / sqrt_a
            sigma = eta * torch.sqrt((1 - a_bar_next) / (1 - a_bar_t)).view(-1, 1, 1, 1) * \
                    torch.sqrt(1 - a_bar_t / a_bar_next.clamp(min=1e-9)).view(-1, 1, 1, 1)
            x = sqrt_an * x0_pred + torch.sqrt(1 - a_bar_next).view(-1, 1, 1, 1) * eps_pred
            if sigma.sum() > 0:
                x = x + sigma * torch.randn_like(x)
        return x
