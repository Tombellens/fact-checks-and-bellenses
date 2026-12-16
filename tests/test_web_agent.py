import copy
import json
import os
from datetime import date
from types import SimpleNamespace as NS

import httpx
import pytest

from fcb.agents import checkable_claims, verdict_rows
from fcb.config import load_config
from fcb.search import SearchFatal, Searcher, blocked, drop_reason, update_dates
from fcb.web_agent import WebAgent, search_rows
from test_agents import _claims

M = "claude-haiku-5-5"
GOOD = "https://www.bls.gov/news/jobs.htm"


@pytest.fixture(autouse=True)
def _contact(monkeypatch):
    monkeypatch.setenv("WIKIMEDIA_CONTACT", "https://example.org")


def _cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"].update(cache=tmp_path / "cache", call_log=tmp_path / "calls.jsonl")
    cfg["web_agent"]["search_backend"] = "exa"
    return cfg


class Block(NS):
    def model_dump(self, mode=None, exclude_none=False):
        return {k: v for k, v in vars(self).items() if v is not None}


class FakeClaude:
    """Searches once, then answers. Claim two first answers without searching."""

    def __init__(self, quote="Unemployment was 6.2 percent"):
        self.sent, self.batches_made, self.quote = [], {}, quote
        self.messages = NS(create=self.reply, batches=NS(create=self.b_create, retrieve=self.b_get, results=self.b_results))

    def reply(self, **p):
        self.sent.append(json.loads(json.dumps(p)))
        msgs = p["messages"]
        searched = any(isinstance(m["content"], list) and any(b.get("type") == "tool_result" for b in m["content"]) for m in msgs)
        usage = NS(model_dump=lambda: {"input_tokens": 1000, "output_tokens": 100})
        base = dict(model=p["model"], usage=usage, id=f"msg{len(self.sent)}")
        if not searched and not ("Claim two" in msgs[0]["content"][0]["text"] and len(msgs) == 1):
            return NS(stop_reason="tool_use", content=[Block(type="thinking", thinking="t", signature="sig"),
                      Block(type="tool_use", id="tu1", name="search", input={"query": "unemployment rate 2021"})], **base)
        out = {"evidence": [{"source": GOOD, "title": "Jobs", "publication_date": "2021-02-05", "quote": self.quote}],
               "motivation": "BLS says so.", "verdict": "true", "misleading_reason": None, "misleading": False}
        return NS(stop_reason="end_turn", content=[Block(type="text", text=json.dumps(out))], **base)

    def b_create(self, requests):
        bid = f"b{len(self.batches_made)}"
        self.batches_made[bid] = [(r["custom_id"], self.reply(**r["params"])) for r in requests]
        return NS(id=bid)

    def b_get(self, bid):
        return NS(processing_status="ended")

    def b_results(self, bid):
        return [NS(custom_id=c, result=NS(type="succeeded", message=m)) for c, m in self.batches_made[bid]]


def _page(url, d="2021-02-05T00:00:00.000Z", title="Jobs", text="body"):
    return {"url": url, "title": title, "publishedDate": d, "text": text, "highlights": ["Unemployment was 6.2 percent."]}


PAGES = [_page(GOOD), _page("https://www.politifact.com/x"), _page("https://a.com/1", d="2021-03-02T00:00:00.000Z"),
         _page("https://a.com/2", d=None), _page("https://a.com/3", text="Last updated: June 4, 2023. body"),
         _page("https://en.wikipedia.org/wiki/Unemployment", d=None)]


def _http(calls, status=200):
    def handler(req):
        if req.url.host == "api.exa.ai":
            calls.append(json.loads(req.content))
            return httpx.Response(status, json={"results": PAGES, "costDollars": {"total": 0.007}})
        assert req.url.host == "en.wikipedia.org"
        if req.url.params["action"] == "query":
            assert req.url.params["rvstart"] == "2021-03-02T00:00:00Z"
            return httpx.Response(200, json={"query": {"pages": [{"revisions": [{"revid": 7, "timestamp": "2021-02-20T10:00:00Z"}]}]}})
        return httpx.Response(200, json={"parse": {"text": "<p>The <b>unemployment rate</b> in 2021 was high, says this old revision.</p>"}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def _agent(cfg, claude, calls, mode, status=200):
    return WebAgent(claude, cfg, M, Searcher(cfg, _http(calls, status), sleep=lambda s: None), mode=mode, poll_seconds=0, log=lambda s: None)


def test_filters():
    pats = load_config()["web_agent"]["blocked_domains"]
    assert blocked("https://www.politifact.com/a", "", pats) and blocked("https://factcheck.afp.com/b", "", pats)
    assert blocked("https://www.washingtonpost.com/politics/fact-checker/x", "", pats)
    assert blocked("https://news.org/x", "FACT CHECK: did it?", pats)
    assert not blocked("https://www.washingtonpost.com/politics/x", "Senate vote", pats)
    assert not blocked("https://notpolitifact.com/x", "", pats)
    assert update_dates("Updated on March 5, 2022 and Last Modified: 2021-01-02") == [date(2022, 3, 5), date(2021, 1, 2)]
    assert update_dates("The target is to be met by June 4, 2030.") == []
    assert drop_reason(_page("https://a.com/2021/02/01/x", d=None), date(2021, 3, 2), pats) is None   # date from the URL


def test_search_shows_only_allowed_pages_and_caches(tmp_path):
    cfg, calls = _cfg(tmp_path), []
    s = Searcher(cfg, _http(calls))
    r = s.search("unemployment rate", "2021-03-02")
    assert [p["url"] for p in r["shown"]] == [GOOD, "https://en.wikipedia.org/w/index.php?oldid=7"]
    assert "old revision" in r["shown"][1]["passage"] and r["shown"][1]["date"] == "2021-02-20"
    assert [p["reason"] for p in r["dropped"]] == ["fact_check", "published_on_or_after_speech", "undated", "updated_on_or_after_speech"]
    assert calls[0]["endPublishedDate"].startswith("2021-03-02") and not any("*" in d for d in calls[0]["excludeDomains"])
    assert s.search("unemployment rate", "2021-03-02")["cached"] and len(calls) == 1


@pytest.mark.parametrize("mode", ["sync", "batch"])
def test_loop(tmp_path, mode):
    cfg, calls, claude = _cfg(tmp_path), [], FakeClaude()
    claims = checkable_claims(_claims())
    res = _agent(cfg, claude, calls, mode).run(claims)
    assert {r["status"] for r in res.values()} == {"ok"} and all(r["web_searches"] == 1 for r in res.values())
    assert all(r["sources_seen"] == 1 and r["quotes_found"] == 1 for r in res.values())
    assert res["C2"]["turns"] == 3                                  # sent back once for not searching
    final = [p for p in claude.sent if any(b["type"] == "tool_result" for m in p["messages"] for b in m["content"])][0]
    assert {"type": "thinking", "thinking": "t", "signature": "sig"} in [b for m in final["messages"] for b in m["content"]]
    assert "politifact" not in json.dumps(claude.sent).lower() and "Democratic" not in json.dumps(claude.sent)
    n = len(claude.sent)
    _agent(cfg, claude, calls, mode).run(claims)
    assert len(claude.sent) == n                                    # finished: nothing sent again
    rows = verdict_rows("web", M, res)
    price = cfg["prices"][M]
    turns = {"C1": 2, "C2": 3}
    for r in rows:
        tok = turns[r["claim_id"]] * (1000 * price["input"] + 100 * price["output"]) / 1e6 * (0.5 if mode == "batch" else 1)
        assert r["cost_usd"] == pytest.approx(tok + 0.007)
    assert {x["drop_reason"] for x in search_rows(M, res)} >= {None, "fact_check", "undated"}


def test_wikipedia_is_not_contacted_without_contact(tmp_path, monkeypatch):
    monkeypatch.delenv("WIKIMEDIA_CONTACT")
    r = Searcher(_cfg(tmp_path), _http([])).search("unemployment rate", "2021-03-02")
    assert [p["url"] for p in r["shown"]] == [GOOD] and "wikipedia_not_available" in [p["reason"] for p in r["dropped"]]


def test_stops_searching_at_the_limit(tmp_path):
    cfg, calls, claude = _cfg(tmp_path), [], FakeClaude()
    cfg["web_agent"]["max_searches_per_claim"] = 1
    _agent(cfg, claude, calls, "sync").run(checkable_claims(_claims()).head(1))
    assert "tool_choice" not in claude.sent[0] and claude.sent[1]["tool_choice"] == {"type": "none"}


def test_invented_quote_is_counted(tmp_path):
    cfg, calls, claude = _cfg(tmp_path), [], FakeClaude(quote="Unemployment was 99 percent")
    r = _agent(cfg, claude, calls, "sync").run(checkable_claims(_claims()).head(1))["C1"]
    assert r["sources_seen"] == 1 and r["quotes_found"] == 0


def test_interrupted_batch_is_collected_not_resent(tmp_path):
    cfg, calls, claude = _cfg(tmp_path), [], FakeClaude()
    claims = checkable_claims(_claims()).head(1)
    with pytest.raises(SearchFatal):
        _agent(cfg, claude, calls, "batch", status=402).run(claims)      # no search credit: the run stops
    assert len(claude.sent) == 1
    r = _agent(cfg, claude, calls, "batch").run(claims)["C1"]
    assert r["status"] == "ok" and len(claude.sent) == 2                 # the first turn was not paid for again
    log = [json.loads(x) for x in open(cfg["paths"]["call_log"])]
    assert sum(x["stage"] == "agent_web" for x in log) == 2
    assert os.environ.get("EXA_API_KEY", "no-key") not in json.dumps(log)


def _brave_http(calls, status=200, body=None):
    raw = {"grounding": {"generic": [
        {"url": GOOD, "title": "Jobs", "snippets": ["Unemployment was 6.2 percent.", "More text."]},
        {"url": "https://www.politifact.com/x", "title": "x", "snippets": ["no"]},
        {"url": "https://a.com/1", "title": "late", "snippets": ["no"]},
        {"url": "https://a.com/2", "title": "undated", "snippets": ["no"]}]},
        "sources": {GOOD: {"age": ["Friday, February 05, 2021", "2021-02-05", "2139 days ago", "2021-02-05T13:00:00Z"]},
                    "https://www.politifact.com/x": {"age": ["", "2021-01-01", ""]},
                    "https://a.com/1": {"age": ["Tuesday, March 02, 2021", "2021-03-02", "x"]}, "https://a.com/2": {"age": []}}}

    def handler(req):
        assert req.url.host == "api.search.brave.com" and req.headers["x-subscription-token"] == "test-key"
        calls.append(json.loads(req.content))
        return httpx.Response(status, json=body or raw)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_brave_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    cfg, calls = _cfg(tmp_path), []
    cfg["web_agent"]["search_backend"] = "brave"
    s = Searcher(cfg, _brave_http(calls), sleep=lambda x: None)
    r = s.search("unemployment " * 100, "2021-03-02")
    assert [p["url"] for p in r["shown"]] == [GOOD] and r["shown"][0]["date"] == "2021-02-05"
    assert [p["reason"] for p in r["dropped"]] == ["fact_check", "published_on_or_after_speech", "undated"]
    assert calls[0]["freshness"].endswith("to2021-03-01") and len(calls[0]["q"].split()) <= 75 and len(calls[0]["q"]) <= 600
    assert "$discard,site=politifact.com" in calls[0]["goggles"].split("\n")
    log = open(cfg["paths"]["call_log"]).read()
    assert json.loads(log)["cost_usd"] == 0.005 and "test-key" not in log


def test_brave_monthly_quota_stops_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    cfg, calls = _cfg(tmp_path), []
    cfg["web_agent"]["search_backend"] = "brave"
    with pytest.raises(SearchFatal):
        Searcher(cfg, _brave_http(calls, 429, {"error": {"code": "QUOTA_LIMITED"}}), sleep=lambda x: None).search("q", "2021-03-02")
    assert len(calls) == 1


def test_brave_needs_confirmed_permission(tmp_path, monkeypatch):
    from fcb.search import require_search_key
    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    cfg = _cfg(tmp_path)
    cfg["web_agent"].update(search_backend="brave", brave_storage_permission=False)
    with pytest.raises(SystemExit, match="terms"):
        require_search_key(cfg)
    cfg["web_agent"]["brave_storage_permission"] = True
    require_search_key(cfg)


def test_bad_key_is_found_before_any_model_call(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    cfg, calls = _cfg(tmp_path), []
    cfg["web_agent"]["search_backend"] = "brave"
    body = {"error": {"status": 422, "detail": "The provided API key is invalid.", "code": "SUBSCRIPTION_TOKEN_INVALID"}}
    with pytest.raises(SearchFatal, match="does not accept the key") as e:
        Searcher(cfg, _brave_http(calls, 422, body), sleep=lambda x: None).check()
    assert len(calls) == 1 and "test-key" not in str(e.value)
    Searcher(cfg, _brave_http(calls), sleep=lambda x: None).check()


def test_later_bill_actions_are_removed():
    from fcb.search import remove_later_actions
    t = "Sponsor: Schrier (Introduced 07/16/2021)\n- **Latest Action:**: Senate - 12/09/2021 Received in the Senate\nThe bill makes interest available."
    out = remove_later_actions("https://www.congress.gov/bill/117th-congress/house-bill/4489", t, date(2021, 12, 8))
    assert "12/09/2021" not in out and "07/16/2021" in out and "makes interest available" in out
    assert remove_later_actions("https://www.cnn.com/x", t, date(2021, 12, 8)) == t


def test_empty_motivation_is_rejected():
    from fcb.schemas import Verdict, validate_check
    v = Verdict(evidence=[], motivation=" ", verdict="insufficient_evidence", misleading_reason=None, misleading=False)
    assert any("motivation is empty" in p for p in validate_check(Verdict, v))
