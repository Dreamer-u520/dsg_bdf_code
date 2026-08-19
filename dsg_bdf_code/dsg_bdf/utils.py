# -*- coding: utf-8 -*-
"""Shared utilities: seeding, logging, io, profiling."""
import logging
import os
import random
import time

import numpy as np


def set_seed(seed):
    """Seed all random sources for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name="dsg_bdf", level=logging.INFO):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s",
                                               "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


LOG = get_logger()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_figure(fig, path, dpi=600):
    ensure_dir(os.path.dirname(path))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    LOG.info("figure saved: %s", path)
    return path


def save_table(df, path):
    ensure_dir(os.path.dirname(path))
    if path.endswith(".xlsx"):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)
    LOG.info("table saved: %s", path)
    return path


class Timer:
    """Wall-clock profiling helper."""

    def __init__(self):
        self.t0 = time.time()

    def elapsed(self):
        return time.time() - self.t0

    def reset(self):
        self.t0 = time.time()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_flops(model, input_shapes, steps=1):
    """Coarse FLOPs estimation by counting parameter-driven MACs on forward.

    A full analytic profiler (fvcore) is avoided for portability; the estimate
    accumulates multiply-accumulate operations of linear and conv layers by
    tracing a single forward pass at the given resolution.
    """
    import torch
    hooks = []
    total = {"macs": 0.0}

    def _conv_hook(module, inp, out):
        x = inp[0]
        c_in = x.shape[1]
        c_out = out.shape[1]
        k = module.kernel_size[0]
        spatial = out.shape[2] * out.shape[3]
        total["macs"] += c_in * c_out * k * k * spatial * x.shape[0]

    def _linear_hook(module, inp, out):
        total["macs"] += module.in_features * module.out_features * out.shape[0]

    def _convtranspose_hook(module, inp, out):
        x = inp[0]
        c_in = x.shape[1]
        c_out = out.shape[1]
        k = module.kernel_size[0]
        spatial = x.shape[2] * x.shape[3]
        total["macs"] += c_in * c_out * k * k * spatial * x.shape[0]

    for mod in model.modules():
        import torch.nn as nn
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, nn.ConvTranspose2d):
            hooks.append(mod.register_forward_hook(_convtranspose_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_linear_hook))

    model.eval()
    with torch.no_grad():
        for _ in range(steps):
            model(*input_shapes)
    for h in hooks:
        h.remove()
    model.train()
    return total["macs"] * 2.0 / 1e9  # GFLOPs


def inference_latency(model, input_shapes, repeats=20):
    """Mean inference latency over repeated forward passes (seconds)."""
    import torch
    model.eval()
    with torch.no_grad():
        for _ in range(2):  # warmup
            model(*input_shapes)
        t0 = time.time()
        for _ in range(repeats):
            model(*input_shapes)
    model.train()
    return (time.time() - t0) / repeats
