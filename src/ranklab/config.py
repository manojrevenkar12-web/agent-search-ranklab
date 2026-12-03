"""Loads config/*.yml."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml


def _root() -> Path:
    env = os.environ.get("RANKLAB_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parents[2]
    return here if (here / "config").is_dir() else Path.cwd()


ROOT = _root()
CONFIG = ROOT / "config"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
DATA = ROOT / "data"


@cache
def load(name: str) -> dict[str, Any]:
    data = yaml.safe_load((CONFIG / f"{name}.yml").read_text(encoding="utf-8"))
    assert isinstance(data, dict), name
    return data
