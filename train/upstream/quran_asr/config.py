"""Loads a YAML config into attribute-style objects; relative paths resolve against training/."""
import argparse
import os
from types import SimpleNamespace

import yaml

TRAINING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _wrap(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def load(path):
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = _wrap(raw)
    cfg.config_path = os.path.abspath(path)
    for key in vars(cfg.paths):
        value = getattr(cfg.paths, key)
        if isinstance(value, str) and not os.path.isabs(value):
            setattr(cfg.paths, key, os.path.normpath(os.path.join(TRAINING_DIR, value)))
    return cfg


def from_args(description):
    """Common command line: every script takes --config."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=os.path.join(TRAINING_DIR, "config", "pilot.yaml"))
    return parser


def manifest_dir(cfg):
    return os.path.join(cfg.paths.data_dir, "manifests", cfg.name)


def audio_path(data_dir, folder, sura, aya):
    """Where a downloaded recording lives: data/audio/<everyayah folder>/SSSAAA.mp3."""
    return os.path.join(data_dir, "audio", folder, f"{sura:03d}{aya:03d}.mp3")
