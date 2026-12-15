"""Extraction pipeline against a fake Batch API client: no network, no spend."""
import copy
import json
import re
from types import SimpleNamespace as NS

import pandas as pd

from fcb.config import load_config
from fcb.costs import total_spend
from fcb.extraction import (STAGES, apply_dedup, assemble, build_dedup_items, build_items, run_dedup,
                            run_stage, speaker_label)
from fcb.schemas import Decomposition, Disambiguation, Selection, api_schema


class FakeBatches:
    """Answers like a model would; sentence 's001' returns broken JSON once, 's002' always."""

    def __init__(self):
        self.batches, self.calls = {}, {}
        self.created = 0

    def create(self, requests):
        self.created += 1
        bid = f"batch{self.created}"
        self.batches[bid] = requests
        return NS(id=bid)

    def retrieve(self, bid):
        return NS(processing_status="ended", request_counts=NS(processing=0, succeeded=len(self.batches[bid])))

    def results(self, bid):
        for req in self.batches[bid]:
            task = req["params"]["messages"][0]["content"][1]["text"]
            m = re.search(r"\[(s\d+)\]", task)
            sid = m.group(1) if m else "dedup"
            n = self.calls[(sid, req["params"]["output_config"]["format"]["schema"]["required"][0])] = \
                self.calls.get((sid, req["params"]["output_config"]["format"]["schema"]["required"][0]), 0) + 1
            text = self._answer(task, req["params"])
            if sid == "s002" or (sid == "s001" and n == 1):
                text = '{"broken": '
            msg = NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=text)], stop_reason="end_turn",
                     model=req["params"]["model"],
                     usage=NS(model_dump=lambda: {"input_tokens": 100, "output_tokens": 50,
                                                  "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 0}))
            yield NS(custom_id=req["custom_id"], result=NS(type="succeeded", message=msg))

    @staticmethod
    def _answer(task, params):
        req = params["output_config"]["format"]["schema"]["required"]
        sentence = task.split("\n", 1)[1]
        if "contains_verifiable_content" in req:
            ok = bool(re.search(r"\d", sentence.split("\n\n")[0]))
            return json.dumps({"contains_verifiable_content": ok, "verifiable_portion": sentence if ok else None,
                               "rejection_category": None if ok else "opinion_or_value_judgment", "reason": "test"})
        if req == ["groups"]:
            return json.dumps({"groups": [{"keep": "k1", "duplicates": ["k3", "k99"], "reason": "same fact"}]})
        if "decision" in req:
            keep = "insulin" not in task
            return json.dumps({"ambiguities": [] if keep else [{"type": "referential", "description": "x",
                               "resolvable_from_context": False, "resolution": None}],
                               "decision": "keep" if keep else "drop",
                               "disambiguated_sentence": "Self-contained claim." if keep else None, "reason": "test"})
        return json.dumps({"claims": [
            {"claim": "Claim A.", "claim_type": "statistical", "attribution": "speaker_asserts",
             "time_reference": "2021", "source_span": "x"},
            {"claim": "Claim B.", "claim_type": "voting_record", "attribution": "reported_speech",
             "time_reference": None, "source_span": "y"}]})


def _setup(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"].update(cache=tmp_path / "cache", call_log=tmp_path / "calls.jsonl", outputs=tmp_path / "out")
    speeches = pd.DataFrame([{"speech_id": "SP1", "date": "2021-03-02", "congress": 117, "chamber": "House",
                              "bioguide_id": "A1", "speaker_name": "Doe, Jane", "speaker_raw": "Ms. DOE",
                              "party": "Democratic", "caucus": "Democratic", "state": "Ohio", "district": 7,
                              "doc_title": "Budget"}])
    texts = ["I ask unanimous consent to speak.", "Unemployment fell to 6 percent in 2021.",
             "The bill costs $5 trillion.", "It passed 220 to 211.", "This is a disgrace.",
             "If we fail, insulin will cost 300 dollars."]
    sents = pd.DataFrame([{"sentence_id": f"SP1-s{i:03d}", "speech_id": "SP1", "sentence": t,
                           "procedural_rule": "unanimous_consent" if i == 0 else None} for i, t in enumerate(texts)])
    return cfg, speeches, sents


def _run_all(cfg, speeches, sents, client):
    results = {}
    for i, st in enumerate(STAGES):
        items = build_items(st, cfg, speeches, sents, results.get(STAGES[i - 1]) if i else None)
        results[st] = run_stage(st, client, cfg, items, poll_seconds=0)
    return results


def test_schemas_are_api_compatible():
    for m in (Selection, Disambiguation, Decomposition):
        s = json.dumps(api_schema(m))
        assert '"additionalProperties": false' in s
        assert '"title"' not in s and '"default"' not in s


def test_speaker_label_has_no_party():
    lab = speaker_label({"speaker_name": "Doe, Jane", "chamber": "House", "state": "Ohio", "district": 7.0, "party": "Democratic"})
    assert lab == "Representative Jane Doe of Ohio, district 7"


def test_pipeline_retry_failure_and_resume(tmp_path):
    cfg, speeches, sents = _setup(tmp_path)
    fake = FakeBatches()
    client = NS(messages=NS(batches=fake))
    results = _run_all(cfg, speeches, sents, client)
    sel = results["selection"]
    assert "SP1-s000" not in sel                       # procedural, never sent
    assert sel["SP1-s001"]["status"] == "ok" and sel["SP1-s001"]["attempts"] == 2   # retried once, then fine
    assert sel["SP1-s002"]["status"] == "failed" and sel["SP1-s002"]["attempts"] == 2
    claims, rejected = assemble(cfg, speeches, sents, results)
    # s001 and s003 pass all stages (2 claims each); s005 is dropped in disambiguation
    assert sorted(claims["claim_id"]) == ["SP1-s001-c00", "SP1-s001-c01", "SP1-s003-c00", "SP1-s003-c01"]
    stages = dict(zip(rejected.sentence_id, rejected.stage))
    assert stages == {"SP1-s000": "procedural", "SP1-s002": "selection", "SP1-s004": "selection",
                      "SP1-s005": "disambiguation"}
    assert "party" in claims.columns and not claims["claim"].str.contains("Democrat").any()
    spent = total_spend(cfg["paths"]["call_log"])
    assert spent > 0
    # Rerun: everything cached, nothing submitted, nothing spent.
    before = fake.created
    _run_all(cfg, speeches, sents, client)
    assert fake.created == before and total_spend(cfg["paths"]["call_log"]) == spent


def test_dedup_links_duplicates_and_ignores_unknown_refs(tmp_path):
    cfg, speeches, sents = _setup(tmp_path)
    client = NS(messages=NS(batches=FakeBatches()))
    claims, _ = assemble(cfg, speeches, sents, _run_all(cfg, speeches, sents, client))
    items = build_dedup_items(cfg, speeches, sents, claims)
    assert len(items) == 1 and "[k4]" in items[0].params["messages"][0]["content"][1]["text"]
    out = apply_dedup(claims, run_dedup(client, cfg, items, poll_seconds=0))
    dup = dict(zip(out.claim_id, out.duplicate_of))
    assert dup["SP1-s003-c00"] == "SP1-s001-c00"          # k3 -> k1
    assert sum(v is not None for v in dup.values()) == 1   # k99 does not exist: ignored
    assert set(out.dedup_status) == {"checked"}
    # changed claims -> new cache key, so a stale grouping is never reused
    changed = claims.copy()
    changed.loc[0, "claim"] = "Different text."
    assert build_dedup_items(cfg, speeches, sents, changed)[0].input_id != items[0].input_id


def test_changed_request_is_rerun_unchanged_is_not(tmp_path):
    cfg, speeches, sents = _setup(tmp_path)
    fake = FakeBatches()
    client = NS(messages=NS(batches=fake))
    _run_all(cfg, speeches, sents, client)
    n = fake.created
    _run_all(cfg, speeches, sents, client)
    assert fake.created == n                         # identical requests: all cached
    speeches2 = speeches.assign(doc_title="A different section title")
    items = build_items("selection", cfg, speeches2, sents, None)
    run_stage("selection", client, cfg, items, poll_seconds=0)
    assert fake.created > n                          # context changed: re-run, not reused


def test_future_years():
    from fcb.extraction import future_years
    assert future_years("Between early 2020 and 2026-02-26, the economy fell.", "2021-02-26") == ["2026-02-26"]
    assert future_years("As of 2021-02-26, 500,000 had died; in 1950 the DPA passed.", "2021-02-26") == []
    assert future_years("The fiscal year 2022 bill funds X; NATO members spend 2 percent by 2024.", "2021-07-27") == []
