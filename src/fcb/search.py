"""Web search for the web agent. Nothing reaches the model before it has passed these filters:

  1. fact-check sites and pages are dropped (blocked_domains, or "fact check" in the title or URL);
  2. pages must be published before the speech date; undated pages are dropped;
  3. pages whose text says they were updated on or after the speech date are dropped;
  4. Wikipedia pages are replaced by the last revision before the speech date, or dropped if
     WIKIMEDIA_CONTACT is not set.

Every dropped page is kept in the search record with its reason. Searches are cached on disk, so a
rerun, or a second model asking the same question, costs nothing.

Known limit: a page edited later without saying so passes. With Exa the first part of the page text is
scanned for update dates; Brave returns passages only, so only those are scanned.
"""
from __future__ import annotations

import fnmatch
import hashlib
import html
import json
import os
import re
import time
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import unquote, urlparse

import httpx

from .cache import ResultCache
from .costs import log_call, search_cost

EXA_URL = "https://api.exa.ai/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/llm/context"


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


def remove_later_actions(url: str, text: str, cutoff: date) -> str:
    """Bill pages keep a status line that is updated for years ("Latest Action: Senate - 12/09/2021 ..."). On
    legislative sites, lines with a status or action date on or after the speech date are removed."""
    host = (urlparse(url).hostname or "").removeprefix("www.")
    if not any(host == h or host.endswith("." + h) for h in ("congress.gov", "govtrack.us", "legiscan.com")):
        return text
    def late(line: str) -> bool:
        if not re.search(r"(?i)latest action|tracker|status|became (?:public )?law|passed|\b\d{1,2}/\d{1,2}/\d{4}", line):
            return False
        for x in re.finditer(_DATE, line):
            g = x.groupdict()
            for y, m, d in ((g["y"], g["m"], g["d"]), (g["y2"], g["mon"], g["d2"]),
                            (g["y3"], g["mon3"], g["d3"]), (g["y4"], g["m4"], g["d4"])):
                if y and (v := _to_date(y, m, d)) and v >= cutoff:
                    return True
        return False
    return "\n".join(x for x in text.split("\n") if not late(x))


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


# ---------------------------------------------------------------- search backends
# Each backend builds a request and turns the answer into the same list of results:
#   {"url", "title", "publishedDate" (or None), "text" (scanned for update dates), "highlights" (shown to the model)}
def _exa_body(query: str, cutoff: date, w: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": query, "type": "auto", "numResults": w["results_fetched"],
        "endPublishedDate": f"{cutoff.isoformat()}T00:00:00.000Z",
        "excludeDomains": [d for d in w["blocked_domains"] if "*" not in d],
        "contents": {"text": {"maxCharacters": w["date_check_chars"]},
                     "highlights": {"query": query, "maxCharacters": w["passage_chars"]}},
    }


def _exa_results(raw: dict[str, Any]) -> list[dict[str, Any]]:
    return raw.get("results") or []


def _brave_body(query: str, cutoff: date, w: dict[str, Any]) -> dict[str, Any]:
    """Brave LLM Context. Queries are limited to 75 words and 600 characters."""
    return {
        "q": " ".join(query.split()[:75])[:600], "country": "US", "search_lang": "en", "spellcheck": False,
        "count": 20, "maximum_number_of_urls": w["results_fetched"], "maximum_number_of_tokens": 8192,
        "freshness": f"1900-01-01to{(cutoff - timedelta(days=1)).isoformat()}",
        "goggles": "\n".join(f"$discard,site={d}" for d in w["blocked_domains"] if "*" not in d),
    }


def _brave_results(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for g in (raw.get("grounding") or {}).get("generic") or []:
        src = (raw.get("sources") or {}).get(g.get("url")) or {}
        # age: ["Monday, January 15, 2024", "2024-01-15", "380 days ago", "2024-01-15T13:45:02Z"], or empty
        day = next((a[:10] for a in src.get("age") or [] if re.match(r"\d{4}-\d\d-\d\d", str(a))), None)
        snippets = [x for x in g.get("snippets") or [] if isinstance(x, str)]
        out.append({"url": g.get("url"), "title": g.get("title") or src.get("title"), "publishedDate": day,
                    "text": "\n".join(snippets), "highlights": snippets})
    return out


BACKENDS = {
    "exa": {"url": EXA_URL, "key": "EXA_API_KEY", "header": "x-api-key", "body": _exa_body, "results": _exa_results},
    "brave": {"url": BRAVE_URL, "key": "BRAVE_API_KEY", "header": "X-Subscription-Token", "body": _brave_body,
              "results": _brave_results},
}


def require_search_key(cfg: dict[str, Any]) -> None:
    w = cfg["web_agent"]
    name = w["search_backend"]
    if name not in BACKENDS:
        raise SystemExit(f"Unknown search backend {name!r}. Set web_agent.search_backend to one of {list(BACKENDS)}.")
    if name == "brave" and not w.get("brave_storage_permission"):
        raise SystemExit("Brave's standard terms (section 3b) forbid storing search results and using them to evaluate AI\n"
                         "models; this pipeline does both. Once Brave has agreed in writing, set\n"
                         "web_agent.brave_storage_permission: true in config.yaml. Nothing was sent.")
    key = BACKENDS[name]["key"]
    if not os.environ.get(key):
        raise SystemExit(f"{key} is not set in this shell. Run: export {key}=... then rerun. Nothing was sent.")


class Searcher:
    """search(query, speech_date) -> {"query", "shown": [...], "dropped": [...], "cached": bool}"""

    def __init__(self, cfg: dict[str, Any], http: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg, self.w = cfg, cfg["web_agent"]
        self.name = self.w["search_backend"]
        self.backend = BACKENDS[self.name]
        self.http = http or httpx.Client(timeout=60, follow_redirects=True)
        self.cache, self.sleep = ResultCache(cfg["paths"]["cache"]), sleep
        self.wikipedia_on = wikipedia_user_agent() is not None

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        b, err = self.backend, ""
        for attempt in range(5):
            try:
                r = self.http.post(b["url"], json=body, headers={b["header"]: os.environ.get(b["key"], "")})
            except httpx.TransportError as e:
                err = type(e).__name__
            else:
                if r.status_code == 200:
                    return r.json()
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                if "SUBSCRIPTION_TOKEN" in r.text or r.status_code == 401:
                    raise SearchFatal(f"{self.name} does not accept the key in {b['key']} "
                                      f"({len(os.environ.get(b['key'], ''))} characters long). Check the key and export it again.")
                if (r.status_code < 500 and r.status_code != 429) or "QUOTA_LIMITED" in r.text:
                    raise SearchFatal(f"{self.name} refused the search. {err}")
            self.sleep(2 ** attempt)
        raise SearchFatal(f"{self.name} failed 5 times. {err}")

    def check(self) -> None:
        """One real search before any model call is paid for: raises SearchFatal if the key or account does not work."""
        self._post(self.backend["body"]("United States Congress", date(2022, 1, 1), self.w))
        log_call(self.cfg["paths"]["call_log"], {"stage": "search", "model": self.name, "query": "(key check)",
                 "web_searches": 1, "cost_usd": search_cost(self.cfg["prices"], self.name), "status": "ok"})

    def search(self, query: str, speech_date: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        w, cutoff = self.w, date.fromisoformat(str(speech_date)[:10])
        body = self.backend["body"](query, cutoff, w)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
        raw = self.cache.get("search", self.name, "raw", key)
        cached = raw is not None
        if raw is None:
            raw = self._post(body)
            cost = (raw.get("costDollars") or {}).get("total")      # Exa reports it, Brave does not
            cost = cost if cost is not None else search_cost(self.cfg["prices"], self.name)
            log_call(self.cfg["paths"]["call_log"], {
                "stage": "search", "model": self.name, "query": query, "cutoff": cutoff.isoformat(),
                "web_searches": 1, "cost_usd": cost, "status": "ok", **(meta or {})})
            self.cache.put("search", self.name, "raw", key, raw)

        shown, dropped = [], []
        for r in self.backend["results"](raw):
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
            passage = remove_later_actions(r["url"], passage, cutoff)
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
