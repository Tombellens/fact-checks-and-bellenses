"""On-disk result cache, keyed by (stage, prompt version, model, input id).

A finished result is never recomputed or re-paid: every stage looks here first.
Layout: cache/{stage}/{prompt_version}/{model}/{sha1(input_id)[:2]}/{safe input id}.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


class ResultCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, stage: str, prompt_version: str, model: str, input_id: str) -> Path:
        h = hashlib.sha1(input_id.encode()).hexdigest()
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", input_id)[:150]
        return self.root / stage / prompt_version / model / h[:2] / f"{safe}-{h[:8]}.json"

    def get(self, stage: str, prompt_version: str, model: str, input_id: str) -> dict[str, Any] | None:
        p = self._path(stage, prompt_version, model, input_id)
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def put(self, stage: str, prompt_version: str, model: str, input_id: str, value: dict[str, Any]) -> None:
        p = self._path(stage, prompt_version, model, input_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, p)  # atomic: an interrupted run never leaves a half-written result

    def has(self, stage: str, prompt_version: str, model: str, input_id: str) -> bool:
        return self._path(stage, prompt_version, model, input_id).exists()
