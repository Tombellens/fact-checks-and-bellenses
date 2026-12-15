"""Claude calls: prompt files, request building, and a resumable Batch API runner.

Every result is validated against a pydantic schema, cached on disk, and logged with its
token usage and cost. Failed items are retried once, then cached as failed (never crash).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .cache import ResultCache
from .config import ROOT
from .costs import log_call, token_cost
from .schemas import api_schema, validate_check

CACHE_1H = {"type": "ephemeral", "ttl": "1h"}  # batch requests run out of order: 5 minutes is too short


@dataclass(frozen=True)
class Prompt:
    name: str          # also the prompt version, e.g. "selection_v1"
    text: str
    sha: str

    @classmethod
    def combine(cls, *names: str, prompts_dir: Path | None = None) -> "Prompt":
        """Several prompt files joined in order; the version is their names joined with '+'."""
        parts = [cls.load(n, prompts_dir) for n in names]
        text = "\n\n".join(p.text.rstrip() for p in parts) + "\n"
        return cls(name="+".join(names), text=text, sha=hashlib.sha256(text.encode()).hexdigest()[:12])

    @classmethod
    def load(cls, name: str, prompts_dir: Path | None = None) -> "Prompt":
        path = (prompts_dir or ROOT / "prompts") / f"{name}.md"
        text = path.read_text(encoding="utf-8")
        return cls(name=name, text=text, sha=hashlib.sha256(text.encode()).hexdigest()[:12])


def build_params(*, model: str, prompt: Prompt, context: str | None, task: str, schema: type[BaseModel],
                 max_tokens: int, effort: str | None) -> dict[str, Any]:
    """System prompt and (if given) a shared context block are cached; the task block varies per item."""
    output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": api_schema(schema)}}
    if effort:
        output_config["effort"] = effort
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": prompt.text, "cache_control": CACHE_1H}],
        "messages": [{
            "role": "user",
            "content": ([{"type": "text", "text": context, "cache_control": CACHE_1H}] if context else [])
                       + [{"type": "text", "text": task}],
        }],
        "output_config": output_config,
    }


def usage_dict(usage: Any) -> dict[str, int]:
    u = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage or {})
    cc = u.get("cache_creation") or {}
    out = {
        "input_tokens": u.get("input_tokens") or 0,
        "output_tokens": u.get("output_tokens") or 0,
        "cache_read_input_tokens": u.get("cache_read_input_tokens") or 0,
        "cache_creation_input_tokens": u.get("cache_creation_input_tokens") or 0,
    }
    if cc:
        out["cache_creation_5m_input_tokens"] = cc.get("ephemeral_5m_input_tokens") or 0
        out["cache_creation_1h_input_tokens"] = cc.get("ephemeral_1h_input_tokens") or 0
    return out


def response_text(msg: Any) -> str:
    return "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")


@dataclass
class Item:
    input_id: str                  # sentence_id or claim_id: the cache key
    params: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)  # copied into the log (e.g. speech_id)


def request_sha(params: dict[str, Any]) -> str:
    """Hash of everything sent to the model: prompt, context, task, model, effort, max_tokens, schema."""
    return hashlib.sha256(json.dumps(params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def custom_id(input_id: str) -> str:
    """Batch custom_ids must be <= 64 chars of [A-Za-z0-9_-]; sentence IDs can be longer."""
    return "i" + hashlib.sha1(input_id.encode()).hexdigest()[:40]


class BatchRunner:
    """Run one stage's items through the Message Batches API, resumably.

    State: cache/_batches/{stage}/{prompt}/{model}/pending.json lists submitted batch IDs and their
    items. A rerun first collects those batches (never resubmits paid work), then submits what is
    still missing. Attempts per item are counted; an item that fails twice is cached as failed.
    """

    def __init__(self, client: Any, cfg: dict[str, Any], stage: str, prompt: Prompt, model: str,
                 schema: type[BaseModel], poll_seconds: int = 60, max_attempts: int = 2,
                 log: Callable[[str], None] = print):
        self.client, self.cfg, self.stage, self.prompt, self.model = client, cfg, stage, prompt, model
        self.schema, self.poll_seconds, self.max_attempts, self.log = schema, poll_seconds, max_attempts, log
        self.cache = ResultCache(cfg["paths"]["cache"])
        self.state_path = Path(cfg["paths"]["cache"]) / "_batches" / stage / prompt.name / model / "pending.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"batches": [], "attempts": {}}
        self.sha: dict[str, str] = {}
        self._sub_sha: str | None = None   # hash of the request a result being handled was produced by

    # -------------------------------------------------------------- public
    def run(self, items: list[Item]) -> dict[str, dict[str, Any]]:
        by_id = {it.input_id: it for it in items}
        self.sha = {it.input_id: request_sha(it.params) for it in items}
        self._collect_pending(by_id, wait=True)
        while True:
            todo = [it for it in items if not self._cached(it.input_id)]
            if not todo:
                break
            self._submit(todo)
            self._collect_pending(by_id, wait=True)
        return {iid: self.cache.get(self.stage, self.prompt.name, self.model, iid) for iid in by_id}

    # -------------------------------------------------------------- internals
    def _cached(self, input_id: str) -> bool:
        """Finished only if the cached result was produced by exactly this request.

        Results from before request hashing (no request_sha) count as finished, so old work
        is not paid for again; any change to the input, effort or max_tokens since then is a miss.
        """
        r = self.cache.get(self.stage, self.prompt.name, self.model, input_id)
        if r is None:
            return False
        stored = r.get("request_sha")
        same = stored is None or stored == self.sha.get(input_id, stored)
        if same and r.get("status") == "failed":
            self._recheck(input_id, r)
        return same

    def _recheck(self, input_id: str, r: dict[str, Any]) -> None:
        """A failed item whose saved answer passes the current checks becomes ok, at no API cost.

        This recovers items failed by a check that has since been relaxed. The answer and its cost are
        unchanged (the cost was logged when the call was made).
        """
        text = r.get("raw_text")
        if not text:
            return
        try:
            parsed = self.schema.model_validate_json(text)
        except ValidationError:
            return
        if validate_check(self.schema, parsed):
            return
        self.cache.put(self.stage, self.prompt.name, self.model, input_id, {
            **{k: v for k, v in r.items() if k not in ("error", "raw_text")},
            "status": "ok", "output": parsed.model_dump(), "recovered_from": r.get("error"),
        })
        self.log(f"[{self.stage}] {input_id}: saved answer passes the current checks; marked ok (no new call)")

    def _akey(self, input_id: str) -> str:
        """Attempts are counted per request version, so a changed request starts at zero."""
        return f"{input_id}|{self.sha.get(input_id, '')}"

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def _submit(self, todo: list[Item]) -> None:
        requests = [{"custom_id": custom_id(it.input_id), "params": it.params} for it in todo]
        batch = self.client.messages.batches.create(requests=requests)
        self.state["batches"].append({"id": batch.id, "items": {custom_id(it.input_id): it.input_id for it in todo},
                                      "shas": {it.input_id: self.sha.get(it.input_id) for it in todo}})
        for it in todo:
            k = self._akey(it.input_id)
            self.state["attempts"][k] = self.state["attempts"].get(k, 0) + 1
        self._save_state()
        self.log(f"[{self.stage}] submitted batch {batch.id} with {len(todo)} requests")

    def _collect_pending(self, by_id: dict[str, Item], wait: bool) -> None:
        for entry in list(self.state["batches"]):
            while True:
                b = self.client.messages.batches.retrieve(entry["id"])
                if b.processing_status == "ended":
                    break
                if not wait:
                    return
                rc = b.request_counts
                self.log(f"[{self.stage}] batch {entry['id']}: {b.processing_status}, "
                         f"{rc.processing} processing, {rc.succeeded} done")
                time.sleep(self.poll_seconds)
            seen = set()
            for res in self.client.messages.batches.results(entry["id"]):
                iid = entry["items"].get(res.custom_id)
                if iid is None:
                    continue
                seen.add(res.custom_id)
                self._sub_sha = entry.get("shas", {}).get(iid)
                self._handle(iid, res, by_id.get(iid), entry["id"])
            for cid, iid in entry["items"].items():  # results missing entirely: count as a failed attempt
                if cid not in seen:
                    self._sub_sha = entry.get("shas", {}).get(iid)
                    self._fail(iid, "no result returned", by_id.get(iid), entry["id"], usage=None)
            self.state["batches"].remove(entry)
            self._save_state()

    def _handle(self, iid: str, res: Any, item: Item | None, batch_id: str) -> None:
        r = res.result
        if r.type != "succeeded":
            err = getattr(getattr(r, "error", None), "type", None) or r.type
            return self._fail(iid, f"batch result {r.type}: {err}", item, batch_id, usage=None)
        msg = r.message
        usage = usage_dict(msg.usage)
        if msg.stop_reason != "end_turn":
            return self._fail(iid, f"stop_reason {msg.stop_reason}", item, batch_id, usage, msg)
        text = response_text(msg)
        try:
            parsed = self.schema.model_validate_json(text)
        except ValidationError as e:
            return self._fail(iid, f"schema validation: {e.errors()[:2]}", item, batch_id, usage, msg)
        problems = validate_check(self.schema, parsed)
        if problems:
            return self._fail(iid, "consistency: " + "; ".join(problems), item, batch_id, usage, msg)
        cost = self._log(iid, item, batch_id, usage, msg.model, "ok")
        self.cache.put(self.stage, self.prompt.name, self.model, iid, {
            "status": "ok", "output": parsed.model_dump(), "model_id": msg.model,
            "prompt_version": self.prompt.name, "prompt_sha": self.prompt.sha,
            "usage": usage, "cost_usd": cost, "batch_id": batch_id,
            "attempts": self.state["attempts"].get(self._akey(iid), 1), "request_sha": self._sub_sha,
        })

    def _fail(self, iid: str, error: str, item: Item | None, batch_id: str, usage: dict | None, msg: Any = None) -> None:
        cost = self._log(iid, item, batch_id, usage, getattr(msg, "model", self.model), "failed", error) if usage else 0.0
        if self.state["attempts"].get(self._akey(iid), 1) >= self.max_attempts:
            self.cache.put(self.stage, self.prompt.name, self.model, iid, {
                "status": "failed", "error": error, "raw_text": response_text(msg) if msg else None,
                "model_id": getattr(msg, "model", self.model), "prompt_version": self.prompt.name,
                "prompt_sha": self.prompt.sha, "usage": usage, "cost_usd": cost, "batch_id": batch_id,
                "attempts": self.state["attempts"].get(self._akey(iid), 1), "request_sha": self._sub_sha,
            })
            self.log(f"[{self.stage}] {iid}: failed after {self.max_attempts} attempts ({error})")
        else:
            self.log(f"[{self.stage}] {iid}: {error}; will retry")

    def _log(self, iid: str, item: Item | None, batch_id: str, usage: dict, model_id: str,
             status: str, error: str | None = None) -> float:
        cost = token_cost(self.cfg["prices"], self.model, usage, batch=True)
        log_call(self.cfg["paths"]["call_log"], {
            "stage": self.stage, "model": self.model, "model_id": model_id,
            "prompt_version": self.prompt.name, "prompt_sha": self.prompt.sha, "input_id": iid,
            **(item.meta if item else {}), "batch": True, "batch_id": batch_id,
            **usage, "web_searches": 0, "cost_usd": cost, "status": status,
            **({"error": error} if error else {}),
        })
        return cost
