"""Fact-checking agents. All three share one instruction file, one input format and one output schema
(schemas.Verdict); they differ only in their evidence source.

  memory: no tools; Message Batches API (built)
  web:    own search tool with a date cutoff before the model sees results (web_agent.py)
  kb:     local index of primary sources filtered by date (not built yet)

Only canonical claims (duplicate_of is empty) are checked. Every agent runs once per model in
config models.agents. Results are cached per (agent stage, prompt version, model, claim_id).
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .llm import BatchRunner, Item, Prompt, build_params
from .schemas import Verdict

AGENTS = ["memory", "web", "kb"]


def agent_prompt(cfg: dict[str, Any], agent: str) -> Prompt:
    p = cfg["agent_settings"]["prompts"]
    return Prompt.combine(p["base"], p[agent])


def claim_task(c: dict[str, Any]) -> str:
    """The per-claim input, identical for every agent. No party, no speaker metadata beyond the claim."""
    tr = c.get("time_reference")
    return (
        "<claim>\n"
        f"Claim: {c['claim']}\n"
        f"Claim type: {c['claim_type']}\n"
        f"Period the claim refers to: {tr if isinstance(tr, str) and tr else 'not stated'}\n"
        f"Attribution: {'the speaker reports what someone else said' if c['attribution'] == 'reported_speech' else 'the speaker asserts this'}\n"
        f"Speech date: {c['date']}\n"
        f"Chamber: {c['chamber']}\n"
        f"Original sentence, for context: {c['sentence']}\n"
        "</claim>"
    )


def checkable_claims(claims: pd.DataFrame) -> pd.DataFrame:
    if "duplicate_of" in claims:
        claims = claims[claims["duplicate_of"].isna()]
    if "flag_future_year" in claims:      # a year after the speech date: an extraction error, not checked
        claims = claims[~claims["flag_future_year"].fillna(False).astype(bool)]
    return claims.reset_index(drop=True)


def memory_items(cfg: dict[str, Any], claims: pd.DataFrame, model: str) -> list[Item]:
    s = cfg["agent_settings"]
    prompt = agent_prompt(cfg, "memory")
    return [
        Item(input_id=c["claim_id"],
             params=build_params(model=model, prompt=prompt, context=None, task=claim_task(c), schema=Verdict,
                                 max_tokens=s["max_tokens"], effort=s.get("effort")),
             meta={"claim_id": c["claim_id"], "speech_id": c["speech_id"], "agent": "memory"})
        for c in claims.to_dict("records")
    ]


def run_memory(client: Any, cfg: dict[str, Any], claims: pd.DataFrame, model: str, poll_seconds: int) -> dict[str, dict]:
    items = memory_items(cfg, claims, model)
    runner = BatchRunner(client, cfg, "agent_memory", agent_prompt(cfg, "memory"), model, Verdict, poll_seconds)
    return runner.run(items) if items else {}


def verdict_rows(agent: str, model: str, results: dict[str, dict]) -> list[dict[str, Any]]:
    """One row per claim x agent x model, in the verdicts.parquet layout."""
    rows = []
    for cid, r in results.items():
        if r is None:
            continue
        out = r.get("output") or {}
        u = r.get("usage") or {}
        rows.append({
            "claim_id": cid, "agent": agent, "model": model, "model_id": r.get("model_id"),
            "prompt_version": r.get("prompt_version"), "status": r.get("status"),
            "verdict": out.get("verdict"), "misleading": out.get("misleading"),
            "misleading_reason": out.get("misleading_reason"),
            "evidence": json.dumps(out.get("evidence", []), ensure_ascii=False),
            "n_evidence": len(out.get("evidence", [])), "motivation": out.get("motivation"),
            "motivation_words": len((out.get("motivation") or "").split()), "recovered_from": r.get("recovered_from"),
            "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
            "cache_read_input_tokens": u.get("cache_read_input_tokens"),
            "cache_creation_input_tokens": u.get("cache_creation_input_tokens"),
            "web_searches": r.get("web_searches", 0), "turns": r.get("turns", 1),
            "sources_seen": r.get("sources_seen"), "quotes_found": r.get("quotes_found"),
            "search_cost_usd": r.get("search_cost_usd", 0.0), "cost_usd": r.get("cost_usd"),
            "error": r.get("error"),
        })
    return rows


def estimate_memory_cost(cfg: dict[str, Any], n_claims: int, model: str, in_tok: int = 1800, out_tok: int = 1200) -> float:
    """Upper-bound guess per claim: system prompt uncached plus claim, output including thinking."""
    p = cfg["prices"][model]
    return n_claims * (in_tok * p["input"] + out_tok * p["output"]) / 1e6 * cfg["prices"]["batch_discount"]
