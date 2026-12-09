"""Build a small fake corpus with the same layout and fields as the real one (for tests only)."""
from __future__ import annotations

import json
import random
from pathlib import Path

MEMBERS = [
    ("A000001", "Alpha, Ann", "Democratic", "Ohio", "House", "Ms. ALPHA"),
    ("B000002", "Beta, Bob", "Republican", "Texas", "House", "Mr. BETA of Texas"),
    ("C000003", "Gamma, Cy", "Democratic", "Maine", "Senate", "Mr. GAMMA"),
    ("D000004", "Delta, Di", "Republican", "Utah", "Senate", "Mrs. DELTA"),
    ("E000005", "Eps, Ed", "Republican", "Iowa", "House", "Mr. EPS"),
    ("F000006", "Phi, Flo", "Democratic", "Oregon", "Senate", "Ms. PHI"),
    ("S000033", "Sanders, Bernard", "Independent", "Vermont", "Senate", "Mr. SANDERS"),
    ("S001191", "Sinema, Kyrsten", "Independent", "Arizona", "Senate", "Ms. SINEMA"),
    ("M001183", "Manchin, Joe", "Independent", "West Virginia", "Senate", "Mr. MANCHIN"),
]
# Party in the 117th per Voteview; the Bioguide partyName above is the CURRENT party.
VOTEVIEW_117 = {"A000001": 100, "B000002": 200, "C000003": 100, "D000004": 200, "E000005": 200,
                "F000006": 100, "S000033": 328, "S001191": 100, "M001183": 100}

SUBSTANTIVE = (
    "The unemployment rate fell to 3.6 percent in March according to the Bureau of Labor Statistics. "
    "H.R. 1319 provided $1.9 trillion in relief, and my colleagues across the aisle voted against it. "
    "If we do nothing, families in my district will pay more for insulin next year. "
    "This is the most important vote of our generation. "
    "In 2019, the Senate confirmed 102 judges, more than in any year since 1980. "
)


def build(root: Path, seed: int = 1) -> tuple[Path, Path, Path]:
    rng = random.Random(seed)
    cr = root / "output"
    bioguide = root / "bioguide_members.json"
    json.dump(
        [{"bioguideId": b, "name": n, "partyName": p, "state": s, "terms": {"item": [{"chamber": c}]}}
         for b, n, p, s, c, _ in MEMBERS],
        open(bioguide, "w"),
    )
    voteview = root / "HS117_members.csv"
    with open(voteview, "w") as fh:
        fh.write("congress,chamber,icpsr,party_code,bioname,bioguide_id\n")
        for b, n, _, _, c, _ in MEMBERS:
            fh.write(f'117,{c},1,{VOTEVIEW_117[b]}.0,"{n.upper()}",{b}\n')
    days = ["2021-01-01", "2021-03-02", "2021-06-15", "2022-12-15", "2023-01-05"]
    for d in days:
        y, m, dd = d.split("-")
        month = ["January", "February", "March", "April", "May", "June", "July", "August",
                 "September", "October", "November", "December"][int(m) - 1]
        jdir = cr / y / f"CREC-{d}" / "json"
        jdir.mkdir(parents=True, exist_ok=True)
        for k, (bid, _, _, _, chamber, label) in enumerate(MEMBERS):
            pg = ("PgH" if chamber == "House" else "PgS") + str(1000 + k)
            doc_id = f"CREC-{d}-pt1-{pg}"
            n_rep = rng.randint(1, 6)
            content = [
                {"kind": "metacharacters", "speaker": "None", "text": f"[[Page {pg[2:]}]]", "turn": "-1", "speaker_bioguide": "None", "itemno": "0"},
                {"kind": "speech", "speaker": "The PRESIDING OFFICER", "text": "The PRESIDING OFFICER. The Senator is recognized.", "turn": "0", "speaker_bioguide": "None", "itemno": "1"},
                {"kind": "speech", "speaker": label, "turn": "1", "speaker_bioguide": bid, "itemno": "2",
                 "text": f"{label}. Mr. President, I ask unanimous consent that I be permitted to speak. " + SUBSTANTIVE * n_rep + "I yield the floor."},
                {"kind": "Unknown", "speaker": "Unknown", "text": "Orphan text whose speaker label was lost by the parser.", "turn": "-1", "itemno": "3"},
                {"kind": "recorder", "speaker": "The RECORDER", "text": "The bill clerk proceeded to call the roll.", "turn": "-1", "speaker_bioguide": "None", "itemno": "4"},
            ]
            doc = {"id": doc_id, "doc_title": f"Topic {k}", "title": "None",
                   "header": {"vol": "167", "num": "1", "wkday": "Tuesday", "month": month, "day": str(int(dd)),
                              "year": y, "chamber": chamber, "pages": pg[2:], "extension": "False"},
                   "content": content}
            json.dump(doc, open(jdir / f"{doc_id}.json", "w"))
        ext = {"id": f"CREC-{d}-pt1-PgE1", "doc_title": "Honoring", "title": "None",
               "header": {"month": month, "day": str(int(dd)), "year": y, "chamber": "House", "extension": "True"},
               "content": [{"kind": "speech", "speaker": "Ms. ALPHA", "speaker_bioguide": "A000001", "turn": "0", "itemno": "1",
                            "text": "Ms. ALPHA. Madam Speaker, " + SUBSTANTIVE * 3}]}
        json.dump(ext, open(jdir / f"CREC-{d}-pt1-PgE1.json", "w"))
    return cr, bioguide, voteview
