"""Web search for the web agent. Nothing reaches the model before it has passed these filters:

  1. fact-check sites and pages are dropped (blocked_domains, or "fact check" in the title or URL);
  2. pages must be published before the speech date; undated pages are dropped;
  3. pages whose text says they were updated on or after the speech date are dropped;
  4. Wikipedia pages are replaced by the last revision before the speech date, or dropped if
     WIKIMEDIA_CONTACT is not set.

Every dropped page is kept in the search record with its reason. Searches are cached on disk, so a
rerun, or a second model asking the same question, costs nothing.

Known limit: a page edited later without saying so passes. Exa's snapshotAsOf would solve this, but
it only reaches back 5 months on the standard plan.
"""
from __future__ import annotations

import fnmatch
import hashlib
import html
import json
import os
import re
import time
from datetime import date
from typing import Any, Callable
from urllib.parse import unquote, urlparse

import httpx

from .cache import ResultCache
from .costs import log_call, search_cost

EXA_URL = "https://api.exa.ai/search"


def wikipedia_user_agent() -> str | None:
    """Wikimedia's robot policy (https://w.wiki/4wJS) asks for contact details in the User-Agent. Whoever runs
    this sets them in WIKIMEDIA_CONTACT (an email address or URL). Without it, Wikipedia is not contacted."""
    contact = os.environ.get("WIKIMEDIA_CONTACT", "").strip()
    return f"fact-check-research/0.1 ({contact})" if contact else None


class SearchFatal(Exception):
    """A problem that would hit every search (bad key, no credit, rejected request): stop the run."""


# ---------------------------------------------------------------- filters
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_DATE = (r"(?:(?P<y>(?:19|20)\d\d)-(?P<m>\d\d)-(?P<d>\d\d)"
         r"|(?P<mon>[A-Z][A-Za-z]{2,8})\.? (?P<d2>\d{1,2})(?:st|nd|rd|th)?,? (?P<y2>(?:19|20)\d\d)"
         r"|(?P<d3>\d{1,2}) (?P<mon3>[A-Z][A-Za-z]{2,8})\.? (?P<y3>(?:19|20)\d\d)"
         r"|(?P<m4>\d{1,2})/(?P<d4>\d{1,2})/(?P<y4>(?:19|20)\d\d))")
_UPDATED = re.compile(
    r"(?i:\b(?:last\s+)?(?:updated|modified|reviewed|edited|revised|published|posted)\b)(?i:\s+on)?[\s:|\-–]*" + _DATE)
_URL_DATE = re.compile(r"/((?:19|20)\d\d)[/-](\d{1,2})[/-](\d{1,2})(?:/|-|$)")
_FACT_CHECK = re.compile(r"fact[\s_-]?check", re.I)


def _to_date(y: Any, m: Any, d: Any) -> date | None:
    try:
        if isinstance(m, str) and not m.isdigit():
            m = _MONTHS[m[:3].lower()]
        return date(int(y), int(m), int(d))
    except (KeyError, ValueError, TypeError):
        return None


def update_dates(text: str) -> list[date]:
    """Dates that the page itself gives as its publication or update date."""
    out = []
    for x in _UPDATED.finditer(text or ""):
        g = x.groupdict()
        for y, m, d in ((g["y"], g["m"], g["d"]), (g["y2"], g["mon"], g["d2"]),
                        (g["y3"], g["mon3"], g["d3"]), (g["y4"], g["m4"], g["d4"])):
            if y and (v := _to_date(y, m, d)):
                out.append(v)
    return out


def published(result: dict[str, Any]) -> date | None:
    p = result.get("publishedDate")
    if p:
        try:
            return date.fromisoformat(str(p)[:10])
        except ValueError:
            pass
    m = _URL_DATE.search(result.get("url") or "")
    return _to_date(*m.groups()) if m else None


def blocked(url: str, title: str | None, patterns: list[str]) -> bool:
    u = urlparse(url.lower())
    host = (u.hostname or "").removeprefix("www.")
    for p in patterns:
        if "*" in p:
            if fnmatch.fnmatch(host + u.path, p):
                return True
        elif host == p or host.endswith("." + p):
            return True
    return bool(_FACT_CHECK.search(u.path) or _FACT_CHECK.search(title or ""))


def drop_reason(result: dict[str, Any], cutoff: date, patterns: list[str]) -> str | None:
    """Why a page may not be shown, or None if it may."""
    if blocked(result["url"], result.get("title"), patterns):
        return "fact_check"
    d = published(result)
    if d is None:
        return "undated"
    if d >= cutoff:
        return "published_on_or_after_speech"
    if any(x >= cutoff for x in update_dates(result.get("text") or "")):
        return "updated_on_or_after_speech"
    return None


# ---------------------------------------------------------------- Wikipedia as of the speech date
def is_wikipedia(url: str) -> bool:
    u = urlparse(url)
    return (u.hostname or "").endswith("wikipedia.org") and u.path.startswith("/wiki/")


def best_passages(paragraphs: list[str], query: str, max_chars: int) -> str:
    """The paragraphs that share most words with the query, in page order."""
    q = {w for w in re.findall(r"[a-z0-9]{3,}", query.lower())}
    score = [len(q & set(re.findall(r"[a-z0-9]{3,}", p.lower()))) for p in paragraphs]
    chosen, size = [], 0
    for i in sorted(range(len(paragraphs)), key=lambda i: (-score[i], i)):
        if chosen and size + len(paragraphs[i]) > max_chars:
            continue
        chosen.append(i)
        size += len(paragraphs[i])
    return "\n".join(paragraphs[i] for i in sorted(chosen))[:max_chars]


def wikipedia_as_of(http: httpx.Client, url: str, cutoff: date, query: str, max_chars: int) -> dict[str, Any] | None:
    """Passages from the last revision before the cutoff, or None if there is none."""
    u = urlparse(url)
    api = f"https://{u.hostname}/w/api.php"
    title = unquote(u.path.removeprefix("/wiki/"))
    r = http.get(api, params={"action": "query", "format": "json", "formatversion": 2, "prop": "revisions",
                              "titles": title, "redirects": 1, "rvlimit": 1, "rvprop": "ids|timestamp",
                              "rvdir": "older", "rvstart": f"{cutoff.isoformat()}T00:00:00Z"},
                 headers={"User-Agent": wikipedia_user_agent() or ""})
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages") or []
    revs = pages[0].get("revisions") if pages else None
    if not revs:
        return None
    r = http.get(api, params={"action": "parse", "format": "json", "formatversion": 2, "prop": "text",
                              "oldid": revs[0]["revid"]}, headers={"User-Agent": wikipedia_user_agent() or ""})
    r.raise_for_status()
    body = re.sub(r"(?s)<(style|script|sup)\b.*?</\1>", "", r.json()["parse"]["text"])
    paras = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"(?s)<(?:p|li)\b[^>]*>(.*?)</(?:p|li)>", body)]
    paras = [re.sub(r"\s+", " ", p) for p in paras if len(p) > 40]
    if not paras:
        return None
    return {"passage": best_passages(paras, query, max_chars), "date": revs[0]["timestamp"][:10],
            "url": f"https://{u.hostname}/w/index.php?oldid={revs[0]['revid']}"}


# ---------------------------------------------------------------- search
def require_search_key(cfg: dict[str, Any]) -> None:
    b = cfg["web_agent"]["search_backend"]
    if b != "exa":
        raise SystemExit(f"Search backend {b!r} is not built. Set web_agent.search_backend to exa.")
    if not os.environ.get("EXA_API_KEY"):
        raise SystemExit("EXA_API_KEY is not set in this shell. Run: export EXA_API_KEY=... then rerun. Nothing was sent.")


class Searcher:
    """search(query, speech_date) -> {"query", "shown": [...], "dropped": [...], "cached": bool}"""

    def __init__(self, cfg: dict[str, Any], http: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg, self.w = cfg, cfg["web_agent"]
        self.http = http or httpx.Client(timeout=60, follow_redirects=True)
        self.cache, self.sleep = ResultCache(cfg["paths"]["cache"]), sleep
        self.wikipedia_on = wikipedia_user_agent() is not None

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        err = ""
        for attempt in range(5):
            try:
                r = self.http.post(EXA_URL, json=body, headers={"x-api-key": os.environ.get("EXA_API_KEY", "")})
            except httpx.TransportError as e:
                err = type(e).__name__
            else:
                if r.status_code == 200:
                    return r.json()
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code < 500 and r.status_code != 429:
                    raise SearchFatal(f"Exa refused the search. {err}")
            self.sleep(2 ** attempt)
        raise SearchFatal(f"Exa failed 5 times. {err}")

    def search(self, query: str, speech_date: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        w, cutoff = self.w, date.fromisoformat(str(speech_date)[:10])
        body = {
            "query": query, "type": "auto", "numResults": w["results_fetched"],
            "endPublishedDate": f"{cutoff.isoformat()}T00:00:00.000Z",
            "excludeDomains": [d for d in w["blocked_domains"] if "*" not in d],
            "contents": {"text": {"maxCharacters": w["date_check_chars"]},
                         "highlights": {"query": query, "maxCharacters": w["passage_chars"]}},
        }
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
        raw = self.cache.get("search", "exa", "raw", key)
        cached = raw is not None
        if raw is None:
            raw = self._post(body)
            cost = (raw.get("costDollars") or {}).get("total")
            cost = cost if cost is not None else search_cost(self.cfg["prices"], "exa")
            log_call(self.cfg["paths"]["call_log"], {
                "stage": "search", "model": "exa", "query": query, "cutoff": cutoff.isoformat(),
                "web_searches": 1, "cost_usd": cost, "status": "ok", **(meta or {})})
            self.cache.put("search", "exa", "raw", key, raw)

        shown, dropped = [], []
        for r in raw.get("results") or []:
            if not r.get("url"):
                continue
            rec = {"url": r["url"], "title": r.get("title"), "date": str(published(r) or "") or None}
            if len(shown) >= w["results_per_search"]:
                dropped.append({**rec, "reason": "beyond_limit"})
                continue
            if is_wikipedia(r["url"]) and not self.wikipedia_on:
                dropped.append({**rec, "reason": "wikipedia_not_available"})
                continue
            if is_wikipedia(r["url"]) and not blocked(r["url"], r.get("title"), w["blocked_domains"]):
                old = self._wikipedia(r["url"], cutoff, query)
                if old:
                    shown.append({**rec, **old})
                else:
                    dropped.append({**rec, "reason": "wikipedia_no_earlier_revision"})
                continue
            why = drop_reason(r, cutoff, w["blocked_domains"])
            passage = "\n[...]\n".join(r.get("highlights") or []) or (r.get("text") or "")[:w["passage_chars"]]
            if why is None and not passage.strip():
                why = "no_text"
            if why:
                dropped.append({**rec, "reason": why})
            else:
                shown.append({**rec, "passage": passage[:w["passage_chars"] + 200]})
        return {"query": query, "shown": shown, "dropped": dropped, "cached": cached}

    def _wikipedia(self, url: str, cutoff: date, query: str) -> dict[str, Any] | None:
        key = hashlib.sha256(f"{url}|{cutoff}|{query}|{self.w['passage_chars']}".encode()).hexdigest()[:24]
        hit = self.cache.get("search", "wikipedia", "raw", key)
        if hit is None:
            for attempt in range(3):
                try:
                    hit = {"page": wikipedia_as_of(self.http, url, cutoff, query, self.w["passage_chars"])}
                    break
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 403:      # refused: respect it and stop asking in this run
                        if self.wikipedia_on:
                            print("Wikipedia refused our requests (403); its pages are dropped for the rest of this run.")
                        self.wikipedia_on = False
                        return None
                    self.sleep(2 ** attempt)
                except (httpx.HTTPError, KeyError, ValueError):
                    self.sleep(2 ** attempt)
            if hit is None:
                return None            # not cached: tried again on a later run
            self.cache.put("search", "wikipedia", "raw", key, hit)
        return hit["page"]


def format_results(s: dict[str, Any]) -> str:
    """What the model sees. Dropped pages are not mentioned beyond their absence."""
    if not s["shown"]:
        return "No usable results published before the speech date. Try different words, or conclude with what you have."
    return "\n\n".join(
        f"<result>\nURL: {r['url']}\nTitle: {r.get('title') or 'untitled'}\nPublished: {r['date']}\n{r['passage']}\n</result>"
        for r in s["shown"])
