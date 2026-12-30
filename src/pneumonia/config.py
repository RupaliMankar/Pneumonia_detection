"""Load config.yaml into dot-accessible namespaces."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import yaml


def _to_namespace(d: dict) -> SimpleNamespace:
    ns = SimpleNamespace()
    for key, value in d.items():
        setattr(ns, key, _to_namespace(value) if isinstance(value, dict) else value)
    return ns


def _set_nested(raw: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split(".")
    node = raw
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot override {dotted_key!r}: {key!r} is not a section")
    node[keys[-1]] = value


def load_config(path: str | Path = "config.yaml", overrides: list[str] | None = None) -> SimpleNamespace:
    """
    Read the YAML file. `overrides` are strings like "training.epochs=2" and win over the file.
    Values are parsed as YAML, so numbers, booleans and lists work.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        _set_nested(raw, key.strip(), yaml.safe_load(value))
    return _to_namespace(raw)


def crop_settings(p: SimpleNamespace) -> str:
    """The settings that change what a cropped image looks like."""
    return f"{p.margin}|{p.saved_size}|{p.mask_threshold}|{p.min_lung_area}"


def lung_crop_enabled(cfg: SimpleNamespace) -> bool:
    return bool(getattr(getattr(cfg, "preprocessing", None), "lung_crop", False))


def apply_lung_crop(cfg: SimpleNamespace) -> SimpleNamespace:
    """
    If lung cropping is on, train on the cropped images and save to separate folders,
    so models trained on the original images are not overwritten.
    """
    if lung_crop_enabled(cfg):
        p = cfg.preprocessing
        done = Path(p.cropped_dir) / "done.txt"
        if not done.exists() or done.read_text() != crop_settings(p):
            raise FileNotFoundError(f"No finished cropped dataset with these settings in {p.cropped_dir}. "
                                    "Run first: python scripts/crop_dataset.py")
        cfg.data.base_dir = p.cropped_dir
        cfg.output.models_dir = "outputs/lungcrop/models"
        cfg.output.plots_dir = "outputs/lungcrop/plots"
    return cfg


def for_architecture(cfg: SimpleNamespace, arch: str) -> SimpleNamespace:
    """A copy of cfg with a different model, so runs never change each other's settings."""
    out = copy.deepcopy(cfg)
    out.model.architecture = arch
    return out
