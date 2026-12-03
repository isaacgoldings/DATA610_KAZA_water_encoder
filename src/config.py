"""Load the central YAML configuration (``config/config.yaml``)."""
from __future__ import annotations

import os

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "config", "config.yaml")


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def load_config(path: str | None = None) -> dict:
    """Read the config and resolve relative paths against the repo root."""
    with open(path or DEFAULT_CONFIG_PATH, "r") as fh:
        cfg = yaml.safe_load(fh)
    cfg["data"]["samples_dir"] = _abs(cfg["data"]["samples_dir"])
    cfg["splits"]["path"] = _abs(cfg["splits"]["path"])
    for key in ("run_dir", "embeddings_dir"):
        cfg["outputs"][key] = _abs(cfg["outputs"][key])
    return cfg
