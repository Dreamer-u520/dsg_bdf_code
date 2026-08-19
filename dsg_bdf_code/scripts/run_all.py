# -*- coding: utf-8 -*-
"""Main entry: run the complete DSG-BDF experiment pipeline.

Usage:
    python scripts/run_all.py            # full experiment pipeline
    python scripts/run_all.py --quick    # minimal fast sanity run
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dsg_bdf.config import load_config
from dsg_bdf.evaluator import run_all
from dsg_bdf.utils import LOG


def apply_quick(cfg):
    """Overwrite key scales for a fast CPU sanity run."""
    cfg["experiment"]["quick"] = True
    cfg["training"]["epochs"] = 1
    cfg["data"]["train_samples"] = 96
    cfg["data"]["val_samples"] = 32
    cfg["data"]["test_samples"] = 48
    cfg["data"]["ood_samples"] = 24
    cfg["comparison"]["infer_steps"] = 10
    cfg["evaluation"]["eval_subset"] = 16
    cfg["evaluation"]["num_seeds"] = 2
    cfg["evaluation"]["sss_repeats"] = 4
    cfg["evaluation"]["sensitivity_epochs"] = 1
    LOG.info("quick mode applied (1 epoch, reduced samples/steps)")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="DSG-BDF full experiment pipeline")
    parser.add_argument("--config", default=None,
                        help="path to config yaml (default: config/config.yaml)")
    parser.add_argument("--quick", action="store_true",
                        help="fast sanity run with reduced scale")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.quick:
        cfg = apply_quick(cfg)
    run_all(cfg=cfg)


if __name__ == "__main__":
    main()
