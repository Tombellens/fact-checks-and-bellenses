"""Cost computation from the price table in config.yaml, and the call log.

Every paid call (Claude or search API) is appended to logs/calls.jsonl as one JSON line.
The log never contains API keys or request bodies; it records IDs, token counts and cost.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()


def token_cost(prices: dict[str, Any], model: str, usage: dict[str, int], batch: bool = False) -> float:
    """USD cost of one Claude response from its usage counts.

    usage keys: input_tokens, output_tokens, cache_read_input_tokens,
    cache_creation_5m_input_tokens, cache_creation_1h_input_tokens
    (cache_creation_input_tokens without a TTL split is billed as 5-minute writes).
    """
    if model not in prices:
        raise KeyError(f"No price for model {model!r}: add it to prices in config.yaml")
    p = prices[model]
    cw_5m = usage.get("cache_creation_5m_input_tokens")
    cw_1h = usage.get("cache_creation_1h_input_tokens", 0) or 0
    if cw_5m is None:
        cw_5m = (usage.get("cache_creation_input_tokens", 0) or 0) - cw_1h
    usd = (
        (usage.get("input_tokens", 0) or 0) * p["input"]
        + (usage.get("output_tokens", 0) or 0) * p["output"]
        + (usage.get("cache_read_input_tokens", 0) or 0) * p["cache_read"]
        + cw_5m * p["cache_write_5m"]
        + cw_1h * p["cache_write_1h"]
    ) / 1_000_000
    if batch:
        usd *= prices.get("batch_discount", 1.0)
    return round(usd, 8)


def search_cost(prices: dict[str, Any], backend: str, n_requests: int = 1) -> float:
    return round(prices["search_per_1k"][backend] * n_requests / 1000, 8)


def log_call(log_path: Path, record: dict[str, Any]) -> None:
    """Append one call record. Adds a UTC timestamp."""
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
    with _LOCK, open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def total_spend(log_path: Path) -> float:
    if not Path(log_path).exists():
        return 0.0
    total = 0.0
    with open(log_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                total += json.loads(line).get("cost_usd", 0.0)
    return round(total, 4)


def check_budget(cfg: dict[str, Any], estimate_usd: float, approved: bool) -> None:
    """Refuse a run above the ask threshold or one that would pass the session cap."""
    spent = total_spend(cfg["paths"]["call_log"])
    cap, ask = cfg["budget"]["session_cap_usd"], cfg["budget"]["ask_above_usd"]
    print(f"Spent so far: ${spent:.2f} of ${cap:.0f}. This run, estimated: ${estimate_usd:.2f}.")
    if spent + estimate_usd > cap:
        raise SystemExit(f"Refusing: this run would take total spend past the ${cap:.0f} cap.")
    if estimate_usd > ask and not approved:
        raise SystemExit(f"Refusing: estimate is above ${ask:.0f}. Rerun with --i-approved after checking.")


def require_api_key() -> None:
    """Stop before any work if ANTHROPIC_API_KEY is not set in this shell (the key is never read from files)."""
    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set in this shell. Run: export ANTHROPIC_API_KEY=... "
                         "(or add that line to ~/.bashrc), then rerun. Nothing was sent.")
