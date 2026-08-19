# -*- coding: utf-8 -*-
"""Evaluate a trained model checkpoint on the test split.

Usage:
    python scripts/evaluate.py --mode dsg_bdf [--split test] [--quick]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from dsg_bdf.config import load_config
from dsg_bdf.utils import set_seed, ensure_dir, LOG
from dsg_bdf.evaluator import get_device, build_model, build_dataloaders, \
    train_or_load, evaluate_model
from dsg_bdf.metrics.metrics import MetricComputer
from dsg_bdf.diffusion.model import MODE_PARAMS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--mode", default="dsg_bdf",
                        choices=sorted(MODE_PARAMS.keys()))
    parser.add_argument("--split", default="test",
                        choices=["test", "val", "ood_fashion", "ood_modanet"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])
    if args.quick:
        cfg["comparison"]["infer_steps"] = 10
        cfg["evaluation"]["eval_subset"] = 16
        cfg["evaluation"]["num_seeds"] = 2

    device = get_device(cfg)
    splits, loaders = build_dataloaders(cfg)
    probe = build_model(cfg, args.mode, device)
    metric = MetricComputer(probe, device, cfg)
    ckpt_dir = os.path.join(cfg["root"], cfg["paths"]["checkpoint_dir"])
    ensure_dir(ckpt_dir)

    model, _ = train_or_load(cfg, args.mode, device, loaders, metric, ckpt_dir)
    scheduler = model.make_scheduler(cfg)
    res = evaluate_model(cfg, model, scheduler, metric, loaders[args.split],
                         device)
    row = {
        "Mode": args.mode, "Split": args.split,
        "CLIP-Score": "%.3f ± %.3f" % res["clip"],
        "DINO-Similarity": "%.3f ± %.3f" % res["dino"],
        "FID": "%.1f ± %.1f" % res["fid"],
        "R-Precision": "%.3f ± %.3f" % res["rprec"],
        "SCI": "%.3f ± %.3f" % res["sci"],
        "Style Stability": "%.3f ± %.3f" % res["sss"],
    }
    for k, v in row.items():
        LOG.info("%-18s %s", k, v)
    out = os.path.join(cfg["root"], cfg["paths"]["table_dir"],
                       "Evaluation_%s_%s.xlsx" % (args.mode, args.split))
    ensure_dir(os.path.dirname(out))
    pd.DataFrame([row]).to_excel(out, index=False)
    LOG.info("evaluation table saved: %s", out)


if __name__ == "__main__":
    main()
