# -*- coding: utf-8 -*-
"""Train a single model configuration.

Usage:
    python scripts/train.py --mode dsg_bdf [--epochs 3] [--quick]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dsg_bdf.config import load_config
from dsg_bdf.utils import set_seed, ensure_dir, LOG
from dsg_bdf.evaluator import get_device, build_model, build_dataloaders, \
    train_or_load
from dsg_bdf.metrics.metrics import MetricComputer
from dsg_bdf.diffusion.model import MODE_PARAMS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--mode", default="dsg_bdf",
                        choices=sorted(MODE_PARAMS.keys()))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])
    if args.quick:
        cfg["training"]["epochs"] = 1
        cfg["data"]["train_samples"] = 96
        cfg["data"]["val_samples"] = 32
        cfg["comparison"]["infer_steps"] = 10
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    device = get_device(cfg)
    splits, loaders = build_dataloaders(cfg)
    probe = build_model(cfg, args.mode, device)
    metric = MetricComputer(probe, device, cfg)
    ckpt_dir = os.path.join(cfg["root"], cfg["paths"]["checkpoint_dir"])
    ensure_dir(ckpt_dir)

    model, info = train_or_load(cfg, args.mode, device, loaders, metric,
                                ckpt_dir, epochs=cfg["training"]["epochs"])
    LOG.info("training complete for mode=%s, best val CLIP-Score=%.4f, "
             "elapsed=%.1f s", args.mode, info.get("best_clip", -1),
             info.get("elapsed", 0.0))


if __name__ == "__main__":
    main()
