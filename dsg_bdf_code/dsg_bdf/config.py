# -*- coding: utf-8 -*-
"""Configuration loader for DSG-BDF."""
import os

import yaml

_DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "config", "config.yaml")


class Config(dict):
    """Dictionary-style config with attribute access and nested helpers."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def get_path(self, key):
        """Resolve a path under the repository root."""
        val = self["paths"][key]
        if os.path.isabs(val):
            return val
        return os.path.normpath(os.path.join(self["root"], val))


def load_config(path=None):
    path = path or _DEFAULT_CONFIG_PATH
    if not os.path.exists(path):
        raise FileNotFoundError("Configuration file not found: %s" % path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = Config(cfg)
    # repository root = parent of the package root (dsg_bdf_code/)
    cfg["root"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return cfg
