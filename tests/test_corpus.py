import copy

import pandas as pd

from fcb.config import load_config
from fcb.corpus import load_speeches, split_sentences, strip_label
from fcb.procedural import procedural_rule
from fcb.sampling import allocate, stratified_sample

from fake_corpus import build


def _cfg(tmp_path):
    cr, bio, vv = build(tmp_path)
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["cr_dir"] = cr
    cfg["paths"]["bioguide"] = bio
    cfg["paths"]["voteview_members"] = vv
    return cfg


def test_strip_label():
    assert strip_label("Mr. BROWN. Madam President, I ask.", "Mr. BROWN") == ("Madam President, I ask.", 11)
    body, n = strip_label("Mr. DAVID SCOTT of Georgia. Mr. Speaker, thanks.", "Mr. DAVID SCOTT of Georgia")
    assert body == "Mr. Speaker, thanks." and n > 0
    # label not matching the speaker field: fallback regex
    body, n = strip_label("Ms. JACKSON LEE. Mr. Speaker, yes.", "Ms. LEE")
    assert body == "Mr. Speaker, yes."


def test_procedural_rules():
    assert procedural_rule("I ask unanimous consent that the order for the quorum call be rescinded.") == "unanimous_consent"
    assert procedural_rule("I yield the floor.") == "yield"
    assert procedural_rule("Madam Speaker, I reserve the balance of my time.") == "yield"
    assert procedural_rule("The unemployment rate fell to 3.6 percent in March.") is None
    assert procedural_rule("The bill passed by unanimous consent in 2019.") is None  # a claim, not a request


def test_window_filters_and_attribution(tmp_path):
    cfg = _cfg(tmp_path)
    df, diag = load_speeches(cfg, "2021-01-03", "2023-01-03", 117)
    assert set(df["date"]) == {"2021-03-02", "2021-06-15", "2022-12-15"}  # Jan 1 2021 and 2023 dates excluded
    assert diag["files_extension_of_remarks"] == 3
    n_members = 9
    assert diag["speech_items_no_bioguide"] == 3 * n_members  # presiding officer turns
    assert diag["unknown_items"] == 3 * n_members
    assert diag["party_source_voteview"] + diag["party_source_override"] == len(df)
    assert not df["text"].str.startswith(("Mr. ", "Ms. ", "Mrs. ")).any() or df["text"].str.startswith("Mr. President").all()
    sin = df[df.bioguide_id == "S001191"].set_index("date")
    assert sin.loc["2021-03-02", "party"] == "Democratic"
    assert sin.loc["2022-12-15", "party"] == "Independent"
    assert (sin["caucus"] == "Democratic").all()
    assert (df[df.bioguide_id == "S000033"]["caucus"] == "Democratic").all()
    # Manchin: Independent today, Democratic in the 117th (Voteview), never an "Independent" stratum
    assert (df[df.bioguide_id == "M001183"]["party"] == "Democratic").all()
    assert set(df["caucus"]) == {"Democratic", "Republican"}


def test_sentences_ids_and_spans(tmp_path):
    cfg = _cfg(tmp_path)
    df, _ = load_speeches(cfg, "2021-01-03", "2023-01-03", 117)
    sp = df.iloc[0].to_dict()
    sents = split_sentences(sp)
    assert sents[0]["sentence_id"] == f"{sp['speech_id']}-s000"
    assert sents[0]["procedural_rule"] == "unanimous_consent"
    assert sents[-1]["procedural_rule"] == "yield"
    # abbreviations do not split sentences
    assert any("H.R. 1319 provided $1.9 trillion" in s["sentence"] for s in sents)
    for s in sents:
        assert sp["text"][s["char_start"]:s["char_end"]].strip() == s["sentence"]


def test_allocate():
    cells = [("House", "D"), ("House", "R"), ("Senate", "D"), ("Senate", "R")]
    even = allocate(50, cells, dict(zip(cells, [100] * 4)))
    assert sum(even.values()) == 50 and set(even.values()) <= {12, 13}
    a = allocate(50, cells, dict(zip(cells, [100, 100, 3, 100])))
    assert a[("Senate", "D")] == 3 and sum(a.values()) == 50


def test_sample_is_deterministic(tmp_path):
    df = pd.DataFrame({
        "speech_id": [f"s{i}" for i in range(200)],
        "bioguide_id": [f"m{i}" for i in range(200)],
        "chamber": ["House", "Senate"] * 100,
        "caucus": ["Democratic"] * 100 + ["Republican"] * 100,
        "n_words_substantive": [300] * 200,
    })
    scfg = {"n_speeches": 20, "seed": 117, "strata": ["chamber", "caucus"], "min_words": 150, "max_words": 1500, "max_per_speaker": 1}
    a, t = stratified_sample(df, scfg)
    b, _ = stratified_sample(df, scfg)
    assert list(a.speech_id) == list(b.speech_id) and len(a) == 20
    assert set(t["sampled"]) == {5}


def test_format_related_bills():
    from fcb.corpus import format_related_bills
    assert format_related_bills([{"congress": "117", "type": "HR", "number": "1319"},
                                 {"congress": "117", "type": "sjres", "number": "7"}]) == \
        "H.R. 1319 (117th Congress); S.J.Res. 7 (117th Congress)"
    assert format_related_bills(None) is None and format_related_bills([]) is None
    assert format_related_bills(["H.R. 5"]) == "H.R. 5"   # unknown shape: kept as text
