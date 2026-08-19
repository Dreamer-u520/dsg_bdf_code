# -*- coding: utf-8 -*-
"""Training loop for DSG-BDF and comparison configurations.

Jointly optimises the diffusion noise objective and the semantic consistency /
structure preservation / style stability objectives (Eq.13) under the unified
computation graph, with AdamW, cosine annealing and mixed precision when a GPU
is available. Records per-step loss components and periodic validation
metrics; saves the best checkpoint by validation CLIP-Score.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from dsg_bdf.utils import LOG, ensure_dir, Timer
from dsg_bdf.metrics.metrics import MetricComputer


def _x0_from_pred(z, t, eps_pred, scheduler, device):
    a_bar = scheduler.alpha_bar[t].to(device)
    sqrt_a = torch.sqrt(a_bar).view(-1, 1, 1, 1)
    sqrt_1a = torch.sqrt(1 - a_bar).view(-1, 1, 1, 1)
    return (z - sqrt_1a * eps_pred) / sqrt_a


class Trainer:
    def __init__(self, cfg, model, device, loss_fn, scheduler):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        tr = cfg["training"]
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=tr["learning_rate"],
            weight_decay=tr["weight_decay"], betas=tuple(tr["betas"]))
        total_steps = max(tr["epochs"] * 100, 1)
        self.lr_sched = (torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps)
            if tr["cosine_annealing"] else None)
        self.use_amp = self._resolve_amp(tr["mixed_precision"])
        self.history = {"step": [], "loss": [], "L_sem": [], "L_str": [],
                        "L_sty": [], "noise": [], "lr": [], "val_clip": []}

    @staticmethod
    def _resolve_amp(flag):
        if flag == "auto":
            return torch.cuda.is_available()
        return bool(flag)

    def train_epoch(self, loader, epoch, max_steps=None):
        self.model.train()
        total_loss, total_noise = 0.0, 0.0
        n = 0
        steps = 0
        for batch in loader:
            if max_steps is not None and steps >= max_steps:
                break
            token_ids = batch["token_ids"].to(self.device)
            text_mask = batch["text_mask"].to(self.device)
            image = batch["image"].to(self.device)
            structure = batch["structure"].to(self.device)
            B = image.shape[0]

            t = self.scheduler.sample_timesteps(
                B, self.device, max_step=self.cfg["diffusion"]["train_timesteps"])
            noise = torch.randn_like(image)
            z_t, _ = self.scheduler.q_sample(image, t, noise)

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                with torch.autocast(device_type="cuda"):
                    eps_pred = self.model(z_t, t, token_ids, text_mask, structure)
                    loss_noise = F.mse_loss(eps_pred, noise)
                    x0_pred = _x0_from_pred(z_t, t, eps_pred, self.scheduler,
                                            self.device)
                    loss_joint, comps = self.loss_fn(x0_pred, image, structure)
                    loss = loss_noise + loss_joint
            else:
                eps_pred = self.model(z_t, t, token_ids, text_mask, structure)
                loss_noise = F.mse_loss(eps_pred, noise)
                x0_pred = _x0_from_pred(z_t, t, eps_pred, self.scheduler,
                                        self.device)
                loss_joint, comps = self.loss_fn(x0_pred, image, structure)
                loss = loss_noise + loss_joint

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                           self.cfg["training"]["grad_clip"])
            self.optimizer.step()
            if self.lr_sched is not None:
                self.lr_sched.step()

            total_loss += float(loss.item())
            total_noise += float(loss_noise.item())
            n += 1
            steps += 1
            self.history["step"].append(epoch * 100 + steps)
            self.history["loss"].append(float(loss.item()))
            self.history["L_sem"].append(float(comps["L_sem"]))
            self.history["L_str"].append(float(comps["L_str"]))
            self.history["L_sty"].append(float(comps["L_sty"]))
            self.history["noise"].append(float(loss_noise.item()))
            self.history["lr"].append(
                self.optimizer.param_groups[0]["lr"])

        if n == 0:
            raise RuntimeError("training loader returned no batches")
        LOG.info("epoch %d done: avg loss %.4f (noise %.4f)",
                 epoch + 1, total_loss / n, total_noise / n)
        return total_loss / n

    @torch.no_grad()
    def validate(self, loader, metric_computer, subset=24):
        self.model.eval()
        samples = min(subset, len(loader.dataset))
        gen_images, ref_images, tokens, masks, structs = [], [], [], [], []
        for i, batch in enumerate(loader):
            if len(gen_images) >= samples:
                break
            token_ids = batch["token_ids"].to(self.device)
            text_mask = batch["text_mask"].to(self.device)
            structure = batch["structure"].to(self.device)
            image = batch["image"].to(self.device)
            gen = self.model.sample(token_ids, text_mask, structure,
                                    self.scheduler,
                                    num_steps=self.cfg["comparison"]["infer_steps"])
            gen_images.append(gen)
            ref_images.append(image)
            tokens.append(token_ids)
            masks.append(text_mask)
            structs.append(structure)
        gen_images = torch.cat(gen_images)[:samples]
        ref_images = torch.cat(ref_images)[:samples]
        tokens = torch.cat(tokens)[:samples]
        masks = torch.cat(masks)[:samples]
        structs = torch.cat(structs)[:samples]
        clip = metric_computer.clip_score(gen_images, tokens, masks)
        self.history["val_clip"].append(clip)
        LOG.info("validation CLIP-Score: %.4f", clip)
        return clip

    def fit(self, train_loader, val_loader, metric_computer, checkpoint_path,
            max_epochs=None):
        ensure_dir(os.path.dirname(checkpoint_path))
        best_clip = -1.0
        timer = Timer()
        epochs = max_epochs or self.cfg["training"]["epochs"]
        for epoch in range(epochs):
            self.train_epoch(train_loader, epoch)
            clip = self.validate(val_loader, metric_computer)
            if clip > best_clip:
                best_clip = clip
                torch.save({"model_state": self.model.state_dict(),
                            "mode": self.model.mode,
                            "epoch": epoch + 1,
                            "val_clip": clip},
                           checkpoint_path)
                LOG.info("best checkpoint updated (CLIP-Score %.4f)", clip)
        LOG.info("training finished in %.1f s", timer.elapsed())
        return {"best_clip": best_clip, "elapsed": timer.elapsed(),
                "history": self.history}
