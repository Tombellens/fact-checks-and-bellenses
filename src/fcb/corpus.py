"""Read the parsed Congressional Record (unitedstates/congressional-record JSON) for one Congress.

One speech = one `speech` item (one speaking turn) with a Bioguide ID, on a floor page
(header.extension == False). Presiding officers and the Clerk have no Bioguide ID and are dropped.
Speech ID = "{file id}-item{itemno}", the same scheme as parl_corpora's sentence corpus.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import date, datetime
from glob import glob
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pysbd

from .procedural import procedural_rule

_SEG = pysbd.Segmenter(language="en", clean=False, char_span=True)
# Fallback speaker label, e.g. "Mr. DAVID SCOTT of Georgia. " or "Ms. JACKSON LEE. "
_LABEL_RX = re.compile(
    r"^\s*(?:Mr|Mrs|Ms|Miss|Dr)\.\s+[A-Z][A-Za-z'’\-. ]*?[A-Z]{2,}[A-Za-z'’\-]*(?:\s+of\s+[A-Z][A-Za-z ]+?)?\.\s+"
)


# An address to the chair near the start marks an Unknown item as probably a speech that lost its speaker.
_CHAIR_RX = re.compile(r"\b(?:Mr\.|Madam|Mrs\.|Ms\.) (?:President|Speaker|Chair(?:man|woman)?)\b")


_BILL_TYPES = {
    "hr": "H.R.", "s": "S.", "hres": "H.Res.", "sres": "S.Res.", "hjres": "H.J.Res.", "sjres": "S.J.Res.",
    "hconres": "H.Con.Res.", "sconres": "S.Con.Res.",
}


def format_related_bills(rb: Any) -> str | None:
    """'H.R. 1319 (117th Congress); S. 937 (117th Congress)' from the parser's related_bills field.

    Accepts lists of dicts ({congress, type, number}, with some key variants) or of strings.
    Unknown shapes fall back to their string form, so nothing is silently lost.
    """
    if not rb:
        return None
    items = rb if isinstance(rb, list) else [rb]
    out = []
    for x in items:
        if isinstance(x, dict):
            t = str(x.get("type") or x.get("bill_type") or "").lower().replace(".", "").replace(" ", "")
            n = x.get("number") or x.get("bill_number")
            c = x.get("congress")
            if t and n:
                label = f"{_BILL_TYPES.get(t, t.upper())} {n}"
                out.append(f"{label} ({c}th Congress)" if c else label)
                continue
        out.append(str(x)[:80])
    seen = list(dict.fromkeys(out))
    return "; ".join(seen[:10]) or None


def _is_none(v: Any) -> bool:
    return v is None or str(v).strip() in ("", "None", "none", "nan", "Unknown")


def _file_date(header: dict) -> date | None:
    try:
        m = datetime.strptime(header["month"], "%B").month
        return date(int(header["year"]), m, int(header["day"]))
    except (KeyError, ValueError, TypeError):
        return None


def strip_label(text: str, speaker: str) -> tuple[str, int]:
    """Remove the leading speaker label. Returns (text, number of characters removed)."""
    prefix = re.match(r"^\s*" + re.escape(speaker.strip()) + r"\.\s*", text)
    m = prefix or _LABEL_RX.match(text)
    if m:
        return text[m.end():], m.end()
    return text, 0


def _years(start: str, end: str) -> list[str]:
    return [str(y) for y in range(int(start[:4]), int(end[:4]) + 1)]


def iter_files(cr_dir: str, start: str, end: str) -> Iterator[str]:
    for y in _years(start, end):
        for day_dir in sorted(glob(os.path.join(cr_dir, y, "CREC-*"))):
            d = os.path.basename(day_dir)[5:15]
            if start <= d < end:
                yield from sorted(glob(os.path.join(day_dir, "json", "*.json")))


VOTEVIEW_PARTY = {100: "Democratic", 200: "Republican", 328: "Independent"}
VOTEVIEW_URL = "https://voteview.com/static/data/out/members/HS{congress}_members.csv"


def ensure_voteview_members(path: Path, congress: int) -> Path:
    """Download Voteview's member file for one Congress if it is not on disk yet."""
    path = Path(path)
    if not path.exists():
        import httpx

        path.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(VOTEVIEW_URL.format(congress=congress), timeout=60, follow_redirects=True)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


class Members:
    """Speaker metadata: party per Congress from Voteview, names and states from the Bioguide cache.

    Party resolution, first match wins (recorded in `party_source`):
      1. config party_overrides with a date range (switches inside a Congress, e.g. Sinema)
      2. Voteview party_code for this member, Congress and chamber
      3. Bioguide partyName (the member's CURRENT party; flagged, may be wrong for past Congresses)
    """

    def __init__(self, bioguide_path: str, voteview_path: str | None, congress: int,
                 party_overrides: list[dict] | None, caucus_overrides: dict[str, str] | None):
        with open(bioguide_path, encoding="utf-8") as fh:
            recs = json.load(fh)
        self.by_id = {r["bioguideId"]: r for r in recs if r.get("bioguideId")}
        self.vv: dict[tuple[str, str], set[str]] = {}
        if voteview_path:
            vv = pd.read_csv(voteview_path, dtype={"bioguide_id": str})
            vv = vv[vv["congress"] == congress]
            for row in vv.itertuples():
                if isinstance(row.bioguide_id, str):
                    name = VOTEVIEW_PARTY.get(int(row.party_code), f"voteview_{int(row.party_code)}")
                    self.vv.setdefault((row.bioguide_id, row.chamber), set()).add(name)
        self.party_overrides = party_overrides or []
        self.caucus_overrides = caucus_overrides or {}

    def _party(self, bioguide: str, chamber: str, on: str) -> tuple[str | None, str]:
        for o in self.party_overrides:
            if o["bioguide"] == bioguide and str(o.get("from", "0000")) <= on < str(o.get("to", "9999")):
                return o["party"], "override"
        parties = self.vv.get((bioguide, chamber))
        if parties and len(parties) == 1:
            return next(iter(parties)), "voteview"
        if parties:
            return "|".join(sorted(parties)), "voteview_multiple"
        r = self.by_id.get(bioguide)
        return (r.get("partyName"), "bioguide_current") if r else (None, "missing")

    def lookup(self, bioguide: str, chamber: str, on: date) -> dict[str, Any]:
        party, source = self._party(bioguide, chamber, on.isoformat())
        r = self.by_id.get(bioguide, {})
        return {
            "speaker_name": r.get("name"),
            "party": party,
            "party_source": source,
            "caucus": self.caucus_overrides.get(bioguide, party),
            "state": r.get("state"),
            "district": r.get("district"),
        }


def load_speeches(cfg: dict[str, Any], start: str, end: str, congress: int) -> tuple[pd.DataFrame, dict]:
    """All floor speeches of one Congress, plus diagnostics on what was excluded."""
    ccfg = cfg["corpus"]
    vv_path = cfg["paths"].get("voteview_members")
    vv_path = ensure_voteview_members(Path(str(vv_path).format(congress=congress)), congress) if vv_path else None
    members = Members(str(cfg["paths"]["bioguide"]), vv_path, congress,
                      ccfg.get("party_overrides"), ccfg.get("caucus_overrides"))
    diag: Counter = Counter()
    rows = []
    for path in iter_files(str(cfg["paths"]["cr_dir"]), start, end):
        diag["files"] += 1
        fname = os.path.basename(path)
        if "-PgD" in fname:
            diag["files_daily_digest"] += 1
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, json.JSONDecodeError):
            diag["files_unreadable"] += 1
            continue
        h = doc.get("header", {}) or {}
        if str(h.get("extension")) == "True":
            diag["files_extension_of_remarks"] += 1
            continue
        d = _file_date(h)
        if d is None:
            diag["files_no_date"] += 1
            continue
        doc_id = doc.get("id") or fname[:-5]
        for it in doc.get("content", []) or []:
            kind = it.get("kind")
            text = " ".join(str(it.get("text", "")).split())
            nw = len(text.split())
            if kind == "Unknown":
                # Parser lost the speaker label; real speech text can sit here. Counted, not used.
                diag["unknown_items"] += 1
                diag["unknown_words"] += nw
                if _CHAIR_RX.search(text[:300]):
                    diag["unknown_items_speechlike"] += 1
                    diag["unknown_words_speechlike"] += nw
                continue
            if kind != "speech":
                continue
            diag["speech_items"] += 1
            bid = it.get("speaker_bioguide")
            if _is_none(bid):
                diag["speech_items_no_bioguide"] += 1
                diag["speech_words_no_bioguide"] += nw
                continue
            speaker = str(it.get("speaker", ""))
            body, offset = strip_label(text, speaker)
            if offset == 0:
                diag["speech_label_not_stripped"] += 1
            m = members.lookup(str(bid), str(h.get("chamber")), d)
            diag[f"party_source_{m['party_source']}"] += 1
            rows.append({
                "speech_id": f"{doc_id}-item{it.get('itemno')}",
                "doc_id": doc_id,
                "itemno": int(it.get("itemno", -1)),
                "turn": int(it.get("turn", -1)),
                "date": d.isoformat(),
                "congress": congress,
                "chamber": h.get("chamber"),
                "doc_title": doc.get("doc_title"),
                "related_bills": format_related_bills(doc.get("related_bills")),
                "related_bills_raw": json.dumps(doc.get("related_bills"))[:500] if doc.get("related_bills") else None,
                "speaker_raw": speaker,
                "bioguide_id": str(bid),
                **m,
                "text": body,
                "label_chars": offset,
                "n_words": len(body.split()),
                "source_file": os.path.relpath(path, str(cfg["paths"]["cr_dir"])),
            })
    df = pd.DataFrame(rows)
    diag["speeches_kept"] = len(df)
    return df, dict(diag)


def split_sentences(speech: dict[str, Any]) -> list[dict[str, Any]]:
    """Sentences of one speech with stable IDs, character spans, and the procedural flag."""
    out = []
    for i, span in enumerate(_SEG.segment(speech["text"])):
        s = span.sent.strip()
        if not s:
            continue
        out.append({
            "sentence_id": f"{speech['speech_id']}-s{i:03d}",
            "speech_id": speech["speech_id"],
            "sentence_idx": i,
            "sentence": s,
            "char_start": span.start,
            "char_end": span.end,
            "n_words": len(s.split()),
            "procedural_rule": procedural_rule(s),
        })
    return out


def substantive_words(sentences: list[dict[str, Any]]) -> int:
    return sum(s["n_words"] for s in sentences if s["procedural_rule"] is None)
