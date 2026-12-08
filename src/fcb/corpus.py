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
from typing import Any, Iterator

import pandas as pd
import pysbd

from .procedural import procedural_rule

_SEG = pysbd.Segmenter(language="en", clean=False, char_span=True)
# Fallback speaker label, e.g. "Mr. DAVID SCOTT of Georgia. " or "Ms. JACKSON LEE. "
_LABEL_RX = re.compile(
    r"^\s*(?:Mr|Mrs|Ms|Miss|Dr)\.\s+[A-Z][A-Za-z'’\-. ]*?[A-Z]{2,}[A-Za-z'’\-]*(?:\s+of\s+[A-Z][A-Za-z ]+?)?\.\s+"
)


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


class Members:
    """Bioguide lookup with date-aware party overrides and caucus coding."""

    def __init__(self, bioguide_path: str, party_overrides: list[dict], caucus_overrides: dict[str, str]):
        with open(bioguide_path, encoding="utf-8") as fh:
            recs = json.load(fh)
        self.by_id = {r["bioguideId"]: r for r in recs if r.get("bioguideId")}
        self.party_overrides = party_overrides or []
        self.caucus_overrides = caucus_overrides or {}

    def lookup(self, bioguide: str, on: date) -> dict[str, Any]:
        r = self.by_id.get(bioguide)
        if r is None:
            return {"speaker_name": None, "party": None, "caucus": None, "state": None, "district": None}
        party = r.get("partyName")
        for o in self.party_overrides:
            if o["bioguide"] == bioguide and on.isoformat() >= str(o["from"]):
                party = o["party"]
        caucus = self.caucus_overrides.get(bioguide, party)
        return {
            "speaker_name": r.get("name"),
            "party": party,
            "caucus": caucus,
            "state": r.get("state"),
            "district": r.get("district"),
        }


def load_speeches(cfg: dict[str, Any], start: str, end: str, congress: int) -> tuple[pd.DataFrame, dict]:
    """All floor speeches of one Congress, plus diagnostics on what was excluded."""
    ccfg = cfg["corpus"]
    members = Members(str(cfg["paths"]["bioguide"]), ccfg.get("party_overrides"), ccfg.get("caucus_overrides"))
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
            m = members.lookup(str(bid), d)
            if m["party"] is None:
                diag["speech_items_bioguide_not_in_cache"] += 1
            rows.append({
                "speech_id": f"{doc_id}-item{it.get('itemno')}",
                "doc_id": doc_id,
                "itemno": int(it.get("itemno", -1)),
                "turn": int(it.get("turn", -1)),
                "date": d.isoformat(),
                "congress": congress,
                "chamber": h.get("chamber"),
                "doc_title": doc.get("doc_title"),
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
