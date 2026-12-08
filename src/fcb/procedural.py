"""Rules that mark procedural floor language.

A sentence matching any rule is removed before claim extraction and saved to
rejected_sentences with stage="procedural" and the rule name as the reason.
Rules are deliberately narrow: a false positive here silently loses a claim,
a false negative only costs one cheap selection call.
"""
from __future__ import annotations

import re

RULES: dict[str, str] = {
    "unanimous_consent": r"\bask(?:s)? unanimous consent\b",
    "without_objection": r"^\s*without objection\b",
    "yield": r"\bI (?:yield|reserve the balance of my time|yield back)\b|\byield(?:s)? (?:the floor|back the balance|myself|\d+ minutes?)\b",
    "quorum": r"\b(?:suggest|note) the absence of a quorum\b|\bquorum call\b",
    "roll_call_request": r"\bask for the yeas and nays\b|\bdemand (?:the yeas and nays|a recorded vote)\b|\bthe clerk will (?:call the roll|report)\b",
    "motion_procedure": r"\bI move (?:to reconsider|that the (?:House|Senate) (?:suspend|adjourn|proceed|resolve))|\bmove(?:s)? the previous question\b|\bmotion to reconsider\b",
    "time_management": r"\bhave no (?:further|more) (?:requests for time|speakers)\b|\bhow much time (?:is|do I have) remaining\b|\bI am prepared to close\b",
    "revise_extend": r"\brevise and extend (?:my|their|his|her) remarks\b|\bhave \d+ legislative days\b",
    "insert_record": r"\bask (?:unanimous consent )?(?:that|to) (?:insert|include) .{0,80}\bin the record\b|\bI include in the record\b|\bsubmit for the record\b",
    "address_chair_only": r"^\s*(?:Mr\.|Madam|Mrs\.|Ms\.) (?:Speaker|President|Chairman|Chair)[,.]?\s*$",
    "thank_colleague": r"^\s*I thank the (?:gentleman|gentlewoman|gentlelady|Senator|chair(?:man|woman)?)\b[^.]{0,60}[.!]?\s*$",
    "parliamentary_inquiry": r"\bparliamentary inquiry\b|\bpoint of order\b",
}
_COMPILED = {name: re.compile(rx, re.IGNORECASE) for name, rx in RULES.items()}


def procedural_rule(sentence: str) -> str | None:
    """Return the name of the first rule the sentence matches, or None."""
    for name, rx in _COMPILED.items():
        if rx.search(sentence):
            return name
    return None
