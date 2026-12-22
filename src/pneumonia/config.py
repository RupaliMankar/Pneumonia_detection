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


def for_architecture(cfg: SimpleNamespace, arch: str) -> SimpleNamespace:
    """A copy of cfg with a different model, so runs never change each other's settings."""
    out = copy.deepcopy(cfg)
    out.model.architecture = arch
    return out
