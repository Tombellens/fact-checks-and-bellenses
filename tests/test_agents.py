import copy
import json
from types import SimpleNamespace as NS

import pandas as pd

from fcb.agents import checkable_claims, claim_task, run_memory, verdict_rows
from fcb.config import load_config
from fcb.schemas import Verdict, api_schema, validate_check


class FakeVerdictBatches:
    """Claim 'C2' first answers with an inconsistent verdict (misleading but false), then correctly."""

    def __init__(self):
        self.batches, self.n = {}, {}

    def create(self, requests):
        bid = f"b{len(self.batches)}"
        self.batches[bid] = requests
        return NS(id=bid)

    def retrieve(self, bid):
        return NS(processing_status="ended", request_counts=NS(processing=0, succeeded=len(self.batches[bid])))

    def results(self, bid):
        for req in self.batches[bid]:
            p = req["params"]
            assert len(p["messages"][0]["content"]) == 1          # no speech context block for agents
            assert "party" not in p["messages"][0]["content"][0]["text"].lower()
            cid = "C2" if "Claim two" in p["messages"][0]["content"][0]["text"] else "C1"
            self.n[cid] = self.n.get(cid, 0) + 1
            bad = cid == "C2" and self.n[cid] == 1
            out = {"verdict": "false" if bad else "true", "misleading": bad,
                   "misleading_reason": "x" if bad else None,
                   "evidence": [{"source": "model knowledge", "title": None, "publication_date": None, "quote": "q"}],
                   "motivation": "The fact holds. So the claim is true."}
            msg = NS(content=[NS(type="text", text=json.dumps(out))], stop_reason="end_turn", model=p["model"],
                     usage=NS(model_dump=lambda: {"input_tokens": 200, "output_tokens": 300,
                                                  "cache_read_input_tokens": 1500, "cache_creation_input_tokens": 0}))
            yield NS(custom_id=req["custom_id"], result=NS(type="succeeded", message=msg))


def _claims():
    base = {"speech_id": "SP1", "date": "2021-03-02", "chamber": "House", "claim_type": "statistical",
            "attribution": "speaker_asserts", "time_reference": "2021", "sentence": "s", "party": "Democratic"}
    return pd.DataFrame([{**base, "claim_id": "C1", "claim": "Claim one.", "duplicate_of": None},
                         {**base, "claim_id": "C2", "claim": "Claim two.", "duplicate_of": None},
                         {**base, "claim_id": "C3", "claim": "Claim one again.", "duplicate_of": "C1"}])


def test_verdict_schema_and_checks():
    assert '"additionalProperties": false' in json.dumps(api_schema(Verdict))
    bad = Verdict(verdict="false", misleading=True, misleading_reason=None, evidence=[], motivation="x.")
    probs = validate_check(Verdict, bad)
    assert any("misleading" in p for p in probs) and any("evidence" in p for p in probs)


def test_claim_task_hides_party():
    t = claim_task(_claims().iloc[0].to_dict())
    assert "Democratic" not in t and "Claim one." in t and "2021-03-02" in t


def test_memory_agent_retries_and_skips_duplicates(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"].update(cache=tmp_path / "cache", call_log=tmp_path / "calls.jsonl")
    claims = checkable_claims(_claims())
    assert list(claims.claim_id) == ["C1", "C2"]
    fake = FakeVerdictBatches()
    res = run_memory(NS(messages=NS(batches=fake)), cfg, claims, "claude-haiku-5-5", poll_seconds=0)
    assert fake.n == {"C1": 1, "C2": 2}
    rows = verdict_rows("memory", "claude-haiku-5-5", res)
    assert {r["verdict"] for r in rows} == {"true"} and all(r["status"] == "ok" for r in rows)
    assert all(r["cost_usd"] > 0 for r in rows)
    run_memory(NS(messages=NS(batches=fake)), cfg, claims, "claude-haiku-5-5", poll_seconds=0)
    assert fake.n == {"C1": 1, "C2": 2}                         # cached: nothing resent
