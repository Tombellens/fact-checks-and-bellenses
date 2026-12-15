"""Claimify extraction: selection -> disambiguation -> decomposition, one Batch API run per stage.

Each stage only sees sentences that passed the previous one. Every rejected sentence is kept
with the stage and reason, so recall can be estimated later from a sample of rejections.

The speaker's party is deliberately NOT shown to the model, so extracted claims do not carry
party labels into the fact-checking agents unless the speech itself mentions party.
"""
from __future__ import annotations

import re

from typing import Any

import pandas as pd

from .llm import BatchRunner, Item, Prompt, build_params
import hashlib

from .schemas import Decomposition, Deduplication, Disambiguation, Selection

STAGES = ["selection", "disambiguation", "decomposition"]
SCHEMAS = {"selection": Selection, "disambiguation": Disambiguation, "decomposition": Decomposition}


def speaker_label(sp: dict[str, Any]) -> str:
    """'Senator Jane Doe of Ohio' / 'Representative John Roe of Texas, district 7' (no party)."""
    name = sp.get("speaker_name") or sp.get("speaker_raw")
    if name and "," in name:  # Bioguide style "Doe, Jane A."
        last, first = [x.strip() for x in name.split(",", 1)]
        name = f"{first} {last}"
    role = "Senator" if sp.get("chamber") == "Senate" else "Representative"
    where = sp.get("state") or ""
    dist = sp.get("district")
    if role == "Representative" and dist not in (None, "") and not pd.isna(dist):
        where = f"{where}, district {int(dist)}"
    return f"{role} {name} of {where}".strip()


def speech_context(sp: dict[str, Any], sents: pd.DataFrame) -> str:
    lines = [f"[{r.sentence_id.rsplit('-', 1)[-1]}] {r.sentence}" for r in sents.itertuples()]
    return (
        "<speech_metadata>\n"
        f"Date of speech: {sp['date']}\n"
        f"Chamber: {sp['chamber']}\n"
        f"Speaker: {speaker_label(sp)}\n"
        f"Speaker label in the Congressional Record: {sp['speaker_raw']}\n"
        f"Congressional Record section title: {sp.get('doc_title') or 'unknown'}\n"
        f"Bills linked to this section by the Government Publishing Office: {sp.get('related_bills') or 'none listed'}\n"
        "</speech_metadata>\n\n"
        "<speech>\n" + "\n".join(lines) + "\n</speech>"
    )


def _short(sentence_id: str) -> str:
    return sentence_id.rsplit("-", 1)[-1]


def build_items(stage: str, cfg: dict[str, Any], speeches: pd.DataFrame, sents: pd.DataFrame,
                prev: dict[str, dict] | None) -> list[Item]:
    ecfg = cfg["extraction"]
    prompt = Prompt.load(ecfg["prompts"][stage])
    model = cfg["models"]["extraction"]
    sp_by_id = {r["speech_id"]: r for r in speeches.to_dict("records")}
    ctx = {sid: speech_context(sp_by_id[sid], g) for sid, g in sents.groupby("speech_id", sort=False)}
    items = []
    for r in sents.itertuples():
        if r.procedural_rule is not None and not pd.isna(r.procedural_rule):
            continue
        if stage == "selection":
            task = f"Target sentence [{_short(r.sentence_id)}]:\n{r.sentence}"
        else:
            p = (prev or {}).get(r.sentence_id)
            if not p or p.get("status") != "ok":
                continue
            out = p["output"]
            if stage == "disambiguation":
                if not out["contains_verifiable_content"]:
                    continue
                task = (f"Target sentence [{_short(r.sentence_id)}], original:\n{r.sentence}\n\n"
                        f"Verifiable content kept by the selection stage:\n{out['verifiable_portion']}")
            else:  # decomposition
                if out["decision"] != "keep":
                    continue
                task = (f"Target sentence [{_short(r.sentence_id)}], original:\n{r.sentence}\n\n"
                        f"Disambiguated content from the previous stage:\n{out['disambiguated_sentence']}")
        params = build_params(model=model, prompt=prompt, context=ctx[r.speech_id], task=task,
                              schema=SCHEMAS[stage], max_tokens=ecfg["max_tokens"][stage],
                              effort=ecfg["effort"].get(stage))
        items.append(Item(input_id=r.sentence_id, params=params,
                          meta={"sentence_id": r.sentence_id, "speech_id": r.speech_id}))
    return items


def run_stage(stage: str, client: Any, cfg: dict[str, Any], items: list[Item], poll_seconds: int) -> dict[str, dict]:
    prompt = Prompt.load(cfg["extraction"]["prompts"][stage])
    runner = BatchRunner(client, cfg, stage, prompt, cfg["models"]["extraction"], SCHEMAS[stage], poll_seconds)
    return runner.run(items) if items else {}


_ISO_DATE = re.compile(r"\b(19\d\d|20\d\d)-(\d\d)-(\d\d)\b")


def future_years(claim: str, speech_date: str) -> list[str]:
    """Full dates (YYYY-MM-DD) in a claim that lie after the speech date.

    The model writes dates in this form only when it anchors a claim in time, so a later one is its own
    'now' leaking in (v3: 'between early 2020 and 2026-02-26'). Bare later years are legitimate
    ('fiscal year 2022', 'by 2024') and are not flagged.
    """
    d = str(speech_date)[:10]
    return sorted({m.group(0) for m in _ISO_DATE.finditer(claim) if m.group(0) > d})


def assemble(cfg: dict[str, Any], speeches: pd.DataFrame, sents: pd.DataFrame,
             results: dict[str, dict[str, dict]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build claims and rejected-sentence tables from the three stages' cached results."""
    meta_cols = ["speech_id", "date", "congress", "chamber", "bioguide_id", "speaker_name", "party", "caucus", "state"]
    sp = speeches.set_index("speech_id")
    prompts = cfg["extraction"]["prompts"]
    claims, rejected = [], []

    def reject(r, stage, category, reason, res=None):
        rejected.append({"sentence_id": r.sentence_id, "speech_id": r.speech_id, "sentence": r.sentence,
                         "stage": stage, "category": category, "reason": reason,
                         "model_id": (res or {}).get("model_id"), "prompt_version": (res or {}).get("prompt_version")})

    for r in sents.itertuples():
        if r.procedural_rule is not None and not pd.isna(r.procedural_rule):
            reject(r, "procedural", r.procedural_rule, "matched procedural rule")
            continue
        sel = results["selection"].get(r.sentence_id)
        if sel is None:
            continue  # not run yet
        if sel["status"] != "ok":
            reject(r, "selection", "failed", sel.get("error"), sel)
            continue
        if not sel["output"]["contains_verifiable_content"]:
            reject(r, "selection", sel["output"]["rejection_category"], sel["output"]["reason"], sel)
            continue
        dis = results["disambiguation"].get(r.sentence_id)
        if dis is None:
            continue
        if dis["status"] != "ok":
            reject(r, "disambiguation", "failed", dis.get("error"), dis)
            continue
        if dis["output"]["decision"] != "keep":
            unresolved = [a["type"] for a in dis["output"]["ambiguities"] if not a["resolvable_from_context"]]
            reject(r, "disambiguation", "unresolvable_" + "+".join(sorted(set(unresolved)) or ["ambiguity"]),
                   dis["output"]["reason"], dis)
            continue
        dec = results["decomposition"].get(r.sentence_id)
        if dec is None:
            continue
        if dec["status"] != "ok":
            reject(r, "decomposition", "failed", dec.get("error"), dec)
            continue
        if not dec["output"]["claims"]:
            reject(r, "decomposition", "no_claims", "decomposition returned no checkable claims", dec)
            continue
        m = sp.loc[r.speech_id]
        for j, c in enumerate(dec["output"]["claims"]):
            claims.append({
                "claim_id": f"{r.sentence_id}-c{j:02d}",
                "sentence_id": r.sentence_id,
                **{k: (m[k] if k in m.index else None) for k in meta_cols if k != "speech_id"},
                "speech_id": r.speech_id,
                **c,
                "sentence": r.sentence,
                "verifiable_portion": sel["output"]["verifiable_portion"],
                "disambiguated_sentence": dis["output"]["disambiguated_sentence"],
                "n_ambiguities": len(dis["output"]["ambiguities"]),
                "extraction_model_id": dec["model_id"],
                "prompt_selection": prompts["selection"], "prompt_disambiguation": prompts["disambiguation"],
                "prompt_decomposition": prompts["decomposition"],
                "prompt_shas": f"{sel['prompt_sha']}/{dis['prompt_sha']}/{dec['prompt_sha']}",
                "flag_future_year": bool(future_years(c["claim"], m["date"])),
            })
    return pd.DataFrame(claims), pd.DataFrame(rejected)


def cached_results(cfg: dict[str, Any], prompts: dict[str, str], sents: pd.DataFrame) -> dict[str, dict[str, dict]]:
    """Read finished results of the three sentence stages from the cache, for any prompt versions."""
    from .cache import ResultCache

    cache, model = ResultCache(cfg["paths"]["cache"]), cfg["models"]["extraction"]
    out: dict[str, dict[str, dict]] = {}
    for stage in STAGES:
        out[stage] = {}
        for sid in sents["sentence_id"]:
            r = cache.get(stage, prompts[stage], model, sid)
            if r is not None:
                out[stage][sid] = r
    return out


# ---------------------------------------------------------------- deduplication (within a speech)
def _dedup_refs(g: pd.DataFrame) -> dict[str, str]:
    return {f"k{i + 1}": cid for i, cid in enumerate(g["claim_id"])}


def _dedup_input_id(speech_id: str, g: pd.DataFrame) -> str:
    """Includes a hash of the claims, so re-extracted claims never reuse a stale grouping."""
    h = hashlib.sha1("\n".join(g["claim_id"] + "\t" + g["claim"]).encode()).hexdigest()[:10]
    return f"{speech_id}-dedup-{h}"


def build_dedup_items(cfg: dict[str, Any], speeches: pd.DataFrame, sents: pd.DataFrame,
                      claims: pd.DataFrame) -> list[Item]:
    ecfg = cfg["extraction"]
    prompt = Prompt.load(ecfg["prompts"]["deduplication"])
    sp_by_id = {r["speech_id"]: r for r in speeches.to_dict("records")}
    items = []
    for speech_id, g in claims.groupby("speech_id", sort=False):
        if len(g) < 2:
            continue
        refs = _dedup_refs(g)
        task = "Claims extracted from this speech:\n" + "\n".join(
            f"[{k}] {c}" for k, c in zip(refs, g["claim"]))
        ctx = speech_context(sp_by_id[speech_id], sents[sents.speech_id == speech_id])
        params = build_params(model=cfg["models"]["extraction"], prompt=prompt, context=ctx, task=task,
                              schema=Deduplication, max_tokens=ecfg["max_tokens"]["deduplication"],
                              effort=ecfg["effort"].get("deduplication"))
        items.append(Item(input_id=_dedup_input_id(speech_id, g), params=params, meta={"speech_id": speech_id}))
    return items


def run_dedup(client: Any, cfg: dict[str, Any], items: list[Item], poll_seconds: int) -> dict[str, dict]:
    prompt = Prompt.load(cfg["extraction"]["prompts"]["deduplication"])
    runner = BatchRunner(client, cfg, "deduplication", prompt, cfg["models"]["extraction"], Deduplication, poll_seconds)
    return runner.run(items) if items else {}


def apply_dedup(claims: pd.DataFrame, results: dict[str, dict]) -> pd.DataFrame:
    """Adds duplicate_of (claim_id of the kept claim, or None) and dedup_status per claim.

    Duplicates stay in the table, linked to the kept claim; agents only check claims with
    duplicate_of == None. Unknown claim numbers in a model answer are ignored.
    """
    claims = claims.copy()
    claims["duplicate_of"] = None
    claims["dedup_status"] = "single"
    for speech_id, g in claims.groupby("speech_id", sort=False):
        if len(g) < 2:
            continue
        res = results.get(_dedup_input_id(speech_id, g))
        if res is None:
            claims.loc[g.index, "dedup_status"] = "not_run"
            continue
        if res["status"] != "ok":
            claims.loc[g.index, "dedup_status"] = "failed"
            continue
        claims.loc[g.index, "dedup_status"] = "checked"
        refs = _dedup_refs(g)
        for grp in res["output"]["groups"]:
            keep = refs.get(grp["keep"])
            if keep is None:
                continue
            for d in grp["duplicates"]:
                if d in refs and refs[d] != keep:
                    claims.loc[claims.claim_id == refs[d], "duplicate_of"] = keep
    return claims


def estimate_cost(cfg: dict[str, Any], items: list[Item], out_tokens: int) -> float:
    """Rough upper bound: every input token uncached (chars/3.5), Batch discount, assumed output size."""
    p = cfg["prices"][cfg["models"]["extraction"]]
    in_tok = sum(len(str(it.params["system"])) + len(str(it.params["messages"])) for it in items) / 3.5
    usd = (in_tok * p["input"] + len(items) * out_tokens * p["output"]) / 1e6
    return usd * cfg["prices"]["batch_discount"]
