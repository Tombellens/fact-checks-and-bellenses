"""The web agent: a tool loop on the Messages API with our own search tool (search.py).

All claims move through the loop together, one model turn per round. In batch mode each round is one
Message Batch (half price); in sync mode the turns run in parallel threads (faster, for small tests).

State per claim is saved after every turn, and a submitted batch is saved before we wait for it, so an
interrupted run continues where it stopped and pays for nothing twice.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from pydantic import ValidationError

from .agents import agent_prompt, claim_task
from .cache import ResultCache
from .costs import log_call, search_cost, token_cost, total_spend
from .llm import Prompt, build_params, custom_id, request_sha, response_text, usage_dict
from .schemas import Verdict, validate_check
from .search import Searcher, format_results

STAGE = "agent_web"
MAX_REPAIRS = 1          # an invalid answer or failed call gets one more chance

SEARCH_TOOL = {
    "name": "search",
    "description": "Search the web for pages published before the speech date. Returns passages with URL, title and date.",
    "strict": True,
    "input_schema": {"type": "object", "additionalProperties": False, "required": ["query"],
                     "properties": {"query": {"type": "string", "description": "What to search for"}}},
}


def web_prompt(cfg: dict[str, Any]) -> Prompt:
    p = agent_prompt(cfg, "web")
    return Prompt(p.name, p.text.replace("{max_searches}", str(cfg["web_agent"]["max_searches_per_claim"])), p.sha)


def first_request(cfg: dict[str, Any], claim: dict[str, Any], model: str) -> dict[str, Any]:
    s = cfg["agent_settings"]
    return {**build_params(model=model, prompt=web_prompt(cfg), context=None, task=claim_task(claim), schema=Verdict,
                           max_tokens=s["max_tokens"], effort=s.get("effort")), "tools": [SEARCH_TOOL]}


def _norm(s: str) -> str:
    s = s.lower().translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    return re.sub(r"\s+", " ", s).strip(" .\"'")


def check_evidence(v: Verdict, searches: list[dict[str, Any]]) -> dict[str, int]:
    """How many cited sources were really shown, and how many quotes are really in the shown passage."""
    pages: dict[str, str] = {}
    for s in searches:
        for r in s["shown"]:
            pages[r["url"]] = pages.get(r["url"], "") + " " + _norm(r["passage"])
    seen = quoted = 0
    for e in v.evidence:
        text = pages.get(e.source.strip())
        if text is None:
            continue
        seen += 1
        parts = [_norm(p) for p in re.split(r"\[?(?:\.\.\.|…)\]?", e.quote) if _norm(p)]
        quoted += bool(parts) and all(p in text for p in parts)
    return {"sources_seen": seen, "quotes_found": quoted}


class WebAgent:
    def __init__(self, client: Any, cfg: dict[str, Any], model: str, searcher: Searcher | None = None,
                 mode: str = "batch", poll_seconds: int = 60, log: Callable[[str], None] = print):
        self.client, self.cfg, self.model, self.mode = client, cfg, model, mode
        self.searcher = searcher or Searcher(cfg)
        self.poll_seconds, self.log = poll_seconds, log
        self.prompt = web_prompt(cfg)
        self.cache = ResultCache(cfg["paths"]["cache"])
        self.max_searches = cfg["web_agent"]["max_searches_per_claim"]
        self.pending_path = Path(cfg["paths"]["cache"]) / "_batches" / STAGE / self.prompt.name / model / "pending.json"

    # ------------------------------------------------------------ public
    def run(self, claims: pd.DataFrame) -> dict[str, dict[str, Any]]:
        ids = list(claims["claim_id"])
        self.states: dict[str, dict[str, Any]] = {}
        for c in claims.to_dict("records"):
            req = first_request(self.cfg, c, self.model)
            sha = request_sha({"req": req, "web": {k: v for k, v in self.cfg["web_agent"].items() if k != "workers"}})
            done = self._get(STAGE, c["claim_id"])
            if done and done.get("request_sha") == sha:
                continue
            st = self._get(STAGE + "_state", c["claim_id"])
            if not st or st["sha"] != sha:
                st = {"claim_id": c["claim_id"], "speech_id": c["speech_id"], "date": str(c["date"])[:10], "sha": sha,
                      "messages": req["messages"], "turn": 0, "repairs": 0, "searches": [], "usage": {}, "token_cost": 0.0}
            self.states[c["claim_id"]] = st
            self.base = {k: v for k, v in req.items() if k != "messages"}   # identical for all claims
        if self.states:
            self.log(f"[{STAGE}] {len(ids) - len(self.states)} claims already done, {len(self.states)} to do")
        self._collect_saved_batch()
        rnd = 0
        while self.states:
            rnd += 1
            spent, cap = total_spend(self.cfg["paths"]["call_log"]), self.cfg["budget"]["session_cap_usd"]
            if spent >= cap:
                raise SystemExit(f"Stopped: total spend ${spent:.2f} reached the ${cap} cap. Progress is saved.")
            self.log(f"[{STAGE}] round {rnd}: {len(self.states)} claims open, total spend ${spent:.2f}")
            self._round(list(self.states))
        return {i: self._get(STAGE, i) for i in ids}

    # ------------------------------------------------------------ one round of model turns
    def _get(self, stage: str, cid: str) -> dict[str, Any] | None:
        return self.cache.get(stage, self.prompt.name, self.model, cid)

    def _put(self, stage: str, cid: str, value: dict[str, Any]) -> None:
        self.cache.put(stage, self.prompt.name, self.model, cid, value)

    def _params(self, st: dict[str, Any]) -> dict[str, Any]:
        p = {**self.base, "messages": st["messages"]}
        if len(st["searches"]) >= self.max_searches:
            p["tool_choice"] = {"type": "none"}          # out of searches: it must answer now
        return p

    def _round(self, ids: list[str]) -> None:
        if self.mode == "sync":
            def call(cid: str) -> tuple[str, Any, str | None]:
                try:
                    return cid, self.client.messages.create(**self._params(self.states[cid])), None
                except Exception as e:                    # the SDK has already retried temporary errors
                    if getattr(e, "status_code", None) in (400, 401, 403, 404):
                        raise
                    return cid, None, f"{type(e).__name__}: {str(e)[:200]}"
            with ThreadPoolExecutor(self.cfg["web_agent"]["workers"]) as ex:
                self._handle_all(list(ex.map(call, ids)), batch=False)
            return
        batch = self.client.messages.batches.create(
            requests=[{"custom_id": custom_id(i), "params": self._params(self.states[i])} for i in ids])
        entry = {"id": batch.id, "items": {custom_id(i): [i, self.states[i]["sha"], self.states[i]["turn"]] for i in ids}}
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        self.pending_path.write_text(json.dumps(entry))
        for i in ids:
            self._put(STAGE + "_state", i, self.states[i])
        self._collect(entry)

    def _collect_saved_batch(self) -> None:
        if self.pending_path.exists():
            entry = json.loads(self.pending_path.read_text())
            self.log(f"[{STAGE}] collecting batch {entry['id']} from an earlier run")
            self._collect(entry)

    def _collect(self, entry: dict[str, Any]) -> None:
        while (b := self.client.messages.batches.retrieve(entry["id"])).processing_status != "ended":
            self.log(f"[{STAGE}] batch {entry['id']}: {b.request_counts.processing} processing, {b.request_counts.succeeded} done")
            time.sleep(self.poll_seconds)
        out, seen = [], set()
        for res in self.client.messages.batches.results(entry["id"]):
            item = entry["items"].get(res.custom_id)
            if item is None:
                continue
            cid, sha, turn = item
            seen.add(cid)
            r = res.result
            st = self.states.get(cid)
            if st is None or st["sha"] != sha or st["turn"] != turn:
                # not part of this run, or already handled before an interruption
                continue
            if r.type == "succeeded":
                out.append((cid, r.message, None))
            else:
                detail = getattr(getattr(r, "error", None), "error", None) or getattr(r, "error", None)
                out.append((cid, None, f"batch result {r.type}: {str(detail)[:200]}"))
        out += [(cid, None, "no result returned") for cid, sha, turn in entry["items"].values()
                if cid not in seen and cid in self.states and (self.states[cid]["sha"], self.states[cid]["turn"]) == (sha, turn)]
        self._handle_all(out, batch=True)
        # Claims of this batch that are outside this run (e.g. a smaller --sample) stay in the pending file.
        left = {k: v for k, v in entry["items"].items()
                if v[0] not in self.states and not self._finished(v[0], v[1]) and self._waiting(v)}
        if left:
            raise SystemExit(f"Batch {entry['id']} holds paid results for {len(left)} claims outside this run. "
                             "Rerun with the same claims and options as before to collect them first.")
        self.pending_path.unlink(missing_ok=True)

    def _finished(self, cid: str, sha: str) -> bool:
        return (self._get(STAGE, cid) or {}).get("request_sha") == sha

    def _waiting(self, item: list[Any]) -> bool:
        st = self._get(STAGE + "_state", item[0])
        return bool(st) and st["sha"] == item[1] and st["turn"] == item[2]

    # ------------------------------------------------------------ handling a turn
    def _handle_all(self, results: list[tuple[str, Any, str | None]], batch: bool) -> None:
        with ThreadPoolExecutor(self.cfg["web_agent"]["workers"]) as ex:       # searches run in parallel
            for f in [ex.submit(self._handle, cid, msg, err, batch) for cid, msg, err in results]:
                f.result()

    def _handle(self, cid: str, msg: Any, err: str | None, batch: bool) -> None:
        st = self.states[cid]
        # Work on a copy: if a search stops the run, the claim's saved state is still the one before this turn.
        new = json.loads(json.dumps(st))
        new["turn"] += 1
        if msg is None:
            return self._retry(new, err or "call failed", None)
        usage = usage_dict(msg.usage)
        cost = token_cost(self.cfg["prices"], self.model, usage, batch=batch)
        for k, v in usage.items():
            new["usage"][k] = new["usage"].get(k, 0) + v
        new["token_cost"] += cost
        new["model_id"] = msg.model

        problems: list[str] = []
        verdict = None
        calls = [b for b in msg.content if b.type == "tool_use"]
        if msg.stop_reason == "end_turn":
            try:
                verdict = Verdict.model_validate_json(response_text(msg))
                problems = validate_check(Verdict, verdict)
                if not new["searches"]:
                    problems.append("you answered without searching; use the search tool first")
                elif verdict.verdict != "insufficient_evidence" and not check_evidence(verdict, new["searches"])["sources_seen"]:
                    problems.append("none of the cited sources is a URL from the search results")
            except ValidationError as e:
                problems = [f"schema validation: {str(e.errors()[:2])[:300]}"]
        elif msg.stop_reason != "tool_use" or not calls:
            problems = [f"stop_reason {msg.stop_reason}"]

        def log_turn() -> None:
            log_call(self.cfg["paths"]["call_log"], {
                "stage": STAGE, "model": self.model, "model_id": msg.model, "prompt_version": self.prompt.name,
                "prompt_sha": self.prompt.sha, "input_id": cid, "claim_id": cid, "speech_id": st["speech_id"],
                "agent": "web", "turn": new["turn"], "batch": batch, "message_id": msg.id, **usage, "web_searches": 0,
                "cost_usd": cost, "status": "failed" if problems else "ok",
                **({"error": "; ".join(problems)} if problems else {})})

        # A batch result is read again if a search stops the run, so it is logged only once the turn is
        # complete. A sync result would be lost, so it is logged at once.
        if not (batch and calls and not problems):
            log_turn()
        if problems:
            return self._retry(new, "; ".join(problems), msg if msg.stop_reason == "end_turn" else None)
        if verdict is not None:
            return self._finish(new, {"status": "ok", "output": verdict.model_dump(), **check_evidence(verdict, new["searches"])})

        # Thinking and tool_use blocks go back unchanged, as the API requires.
        new["messages"].append({"role": "assistant", "content": [b.model_dump(mode="json", exclude_none=True) for b in msg.content]})
        answers = []
        for b in calls:
            q = str((b.input or {}).get("query") or "").strip()
            if len(new["searches"]) >= self.max_searches or not q:
                answers.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                "content": "No searches left." if q else "Empty query."})
                continue
            s = self.searcher.search(q, st["date"], {"claim_id": cid, "speech_id": st["speech_id"], "for_model": self.model})
            new["searches"].append(s)
            answers.append({"type": "tool_result", "tool_use_id": b.id, "content": format_results(s)})
        left = self.max_searches - len(new["searches"])
        answers.append({"type": "text", "text": f"Searches left: {left}." if left else "No searches left. Give your final answer now."})
        new["messages"].append({"role": "user", "content": answers})
        if batch:
            log_turn()
        self._save(new)

    def _save(self, new: dict[str, Any]) -> None:
        self._put(STAGE + "_state", new["claim_id"], new)
        self.states[new["claim_id"]] = new

    def _retry(self, new: dict[str, Any], error: str, answer: Any) -> None:
        """One more chance: an invalid answer is sent back with the problems; a failed call is repeated."""
        if new["repairs"] >= MAX_REPAIRS:
            self.log(f"[{STAGE}] {new['claim_id']}: failed ({error})")
            return self._finish(new, {"status": "failed", "error": error,
                                      "raw_text": response_text(answer) if answer is not None else None})
        new["repairs"] += 1
        if answer is not None and answer.content:
            new["messages"].append({"role": "assistant", "content": [b.model_dump(mode="json", exclude_none=True) for b in answer.content]})
            new["messages"].append({"role": "user", "content": [{"type": "text", "text": f"Your answer has a problem: {error}. Correct it and answer again."}]})
        self._save(new)

    def _finish(self, st: dict[str, Any], result: dict[str, Any]) -> None:
        # Searches are charged at list price, also when they came from our cache, so that costs per
        # claim do not depend on which model ran first. calls.jsonl has the money actually spent.
        searches = search_cost(self.cfg["prices"], self.cfg["web_agent"]["search_backend"], len(st["searches"]))
        self._put(STAGE, st["claim_id"], {
            **result, "model_id": st.get("model_id"), "prompt_version": self.prompt.name, "prompt_sha": self.prompt.sha,
            "usage": st["usage"], "cost_usd": round(st["token_cost"] + searches, 8), "search_cost_usd": searches,
            "web_searches": len(st["searches"]), "searches": st["searches"], "turns": st["turn"], "request_sha": st["sha"]})
        self.states.pop(st["claim_id"], None)


def search_rows(model: str, results: dict[str, dict]) -> list[dict[str, Any]]:
    """One row per page found, shown or dropped: the audit trail for the date and fact-check filters."""
    rows = []
    for cid, r in results.items():
        for i, s in enumerate((r or {}).get("searches") or []):
            pages = [{**p, "shown": True, "reason": None} for p in s["shown"]] + [{**p, "shown": False} for p in s["dropped"]]
            for p in pages or [{}]:
                rows.append({"claim_id": cid, "model": model, "search_no": i + 1, "query": s["query"], "url": p.get("url"),
                             "title": p.get("title"), "date": p.get("date"), "shown": p.get("shown", False),
                             "drop_reason": p.get("reason") if p else "no_results", "passage": p.get("passage")})
    return rows


def estimate_web_cost(cfg: dict[str, Any], n_claims: int, model: str, mode: str,
                      in_tok: int = 18000, out_tok: int = 2500) -> float:
    """Cautious guess per claim: all searches used, tokens summed over the turns. Replace with pilot numbers."""
    p = cfg["prices"][model]
    tokens = (in_tok * p["input"] + out_tok * p["output"]) / 1e6 * (cfg["prices"]["batch_discount"] if mode == "batch" else 1)
    return n_claims * (tokens + search_cost(cfg["prices"], cfg["web_agent"]["search_backend"], cfg["web_agent"]["max_searches_per_claim"]))
