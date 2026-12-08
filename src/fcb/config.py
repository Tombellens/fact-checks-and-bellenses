"""Load config.yaml. One shared config object for every stage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # Resolve relative project paths against the repo root; absolute data paths stay as they are.
    for key, val in cfg["paths"].items():
        p = Path(val)
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
    return cfg


def congress_window(cfg: dict[str, Any], congress: int | None = None) -> tuple[str, str]:
    congress = congress or cfg["corpus"]["congress"]
    try:
        start, end = cfg["corpus"]["congress_dates"][congress]
    except KeyError as e:
        raise SystemExit(f"Add congress {congress} to corpus.congress_dates in config.yaml") from e
    return str(start), str(end)
