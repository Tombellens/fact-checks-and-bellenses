"""Pydantic schemas for every model output. Each is also sent as the JSON schema in output_config.format."""
from __future__ import annotations

import copy
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- extraction
class Selection(_Strict):
    contains_verifiable_content: bool
    verifiable_portion: Optional[str]
    rejection_category: Optional[Literal[
        "opinion_or_value_judgment", "prediction_promise_or_intention", "hypothetical_or_conditional",
        "rhetorical_question_or_exhortation", "ceremonial_or_procedural", "private_or_unknowable",
        "too_vague", "other",
    ]]
    reason: str


class Ambiguity(_Strict):
    type: Literal["referential", "temporal", "scope_or_measure", "structural", "speaker_reference", "other"]
    description: str
    resolvable_from_context: bool
    resolution: Optional[str]


class Disambiguation(_Strict):
    ambiguities: list[Ambiguity]
    decision: Literal["keep", "drop"]
    disambiguated_sentence: Optional[str]
    reason: str


ClaimType = Literal["statistical", "voting_record", "legislative_content", "historical_event", "causal", "other"]


class Claim(_Strict):
    claim: str
    claim_type: ClaimType
    attribution: Literal["speaker_asserts", "reported_speech"]
    time_reference: Optional[str]
    source_span: str


class Decomposition(_Strict):
    claims: list[Claim]


class DuplicateGroup(_Strict):
    keep: str
    duplicates: list[str]
    reason: str


class Deduplication(_Strict):
    groups: list[DuplicateGroup]


# ---------------------------------------------------------------- fact-checking agents (shared by all three)
class Evidence(_Strict):
    source: str                       # URL (web), document ID (knowledge base), or "model knowledge" (memory)
    title: Optional[str]
    publication_date: Optional[str]   # YYYY-MM-DD, or YYYY-MM / YYYY if that is all that is known
    quote: str                        # the exact passage relied on (memory agent: the recalled fact, in its own words)


class Verdict(_Strict):
    # Field order matters: structured output is written in this order, so the model must state its
    # evidence and reasoning before it commits to a verdict. With the verdict first (agent_base_v1),
    # 4 of Sonnet's 26 "false" verdicts contradicted their own motivation.
    evidence: list[Evidence]
    motivation: str                   # 2-4 sentences
    verdict: Literal["true", "false", "insufficient_evidence"]
    misleading_reason: Optional[str]
    misleading: bool                  # true but misleading (cherry-picked, missing context, wrong baseline)


# ---------------------------------------------------------------- helpers
_DROP_KEYS = {"title", "default", "description"}


def api_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for output_config.format: no titles/defaults, additionalProperties false everywhere."""
    schema = copy.deepcopy(model.model_json_schema())

    def clean(node: Any) -> Any:
        if isinstance(node, dict):
            node = {k: clean(v) for k, v in node.items() if k not in _DROP_KEYS or not isinstance(v, (str, int, float, type(None)))}
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                node.setdefault("required", list(node.get("properties", {}).keys()))
            return node
        if isinstance(node, list):
            return [clean(x) for x in node]
        return node

    return clean(schema)


def validate_check(model: type[BaseModel], obj: BaseModel) -> list[str]:
    """Consistency checks the JSON schema cannot express. Returns a list of problems (empty if fine)."""
    problems = []
    if isinstance(obj, Selection):
        if obj.contains_verifiable_content and not obj.verifiable_portion:
            problems.append("verifiable but verifiable_portion is empty")
        if not obj.contains_verifiable_content and obj.rejection_category is None:
            problems.append("rejected but rejection_category is null")
    if isinstance(obj, Disambiguation):
        if obj.decision == "keep" and not obj.disambiguated_sentence:
            problems.append("keep but disambiguated_sentence is empty")
    if isinstance(obj, Deduplication):
        refs = [g.keep for g in obj.groups] + [d for g in obj.groups for d in g.duplicates]
        if len(refs) != len(set(refs)):
            problems.append("a claim appears in more than one place")
        if any(not g.duplicates for g in obj.groups):
            problems.append("group without duplicates")
    if isinstance(obj, Verdict):
        if obj.misleading and not obj.misleading_reason:
            problems.append("misleading but misleading_reason is empty")
        if obj.misleading and obj.verdict != "true":
            problems.append("misleading flag is only for claims judged true")
        if obj.verdict != "insufficient_evidence" and not obj.evidence:
            problems.append("true/false verdict without evidence")
        if not obj.motivation.strip():
            problems.append("motivation is empty; explain in 2-4 sentences what the evidence shows")
        # Motivation length is not checked: a naive sentence count splits "H.R. 3146" and "U.S.", and a
        # longer motivation is not wrong. It is reported in verdicts.parquet (motivation_words) instead.
    if isinstance(obj, Decomposition):
        for c in obj.claims:
            if not c.claim.strip():
                problems.append("empty claim text")
    return problems
