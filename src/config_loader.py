"""
Single source of truth. Import anywhere:
    from src.config_loader import cfg
    lr = cfg.training.learning_rate
"""

import yaml
from pathlib import Path
from types import SimpleNamespace


def _dict_to_namespace(d: dict) -> SimpleNamespace:
    """Recursively convert nested dict → dot-accessible SimpleNamespace."""
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, _dict_to_namespace(v) if isinstance(v, dict) else v)
    return ns


def load_config(path: str = None) -> SimpleNamespace:
    if path is None:
        root = Path(__file__).resolve().parent.parent
        path = root / "configs" / "config.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _dict_to_namespace(raw)


# Module-level singleton — import this directly
cfg = load_config()