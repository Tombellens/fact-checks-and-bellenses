"""Compare two prompt versions sentence by sentence, from cached results only (no API calls).

For every sentence: where it was rejected (stage and category) or which claims it produced,
under version A and version B. Writes outputs/compare_{a}_{b}{_testN}.csv.

Usage:
  python scripts/compare_prompt_versions.py --a v1 --b v2 --speeches 5
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fcb.config import load_config  # noqa: E402
from fcb.extraction import STAGES, assemble, cached_results  # noqa: E402

PROMPT_STEMS = {"selection": "selection", "disambiguation": "disambiguation", "decomposition": "decomposition"}


def outcome(cfg, speeches, sents, version):
    prompts = {st: f"{PROMPT_STEMS[st]}_{version}" for st in STAGES}
    c = copy.deepcopy(cfg)
    c["extraction"]["prompts"].update(prompts)
    claims, rejected = assemble(c, speeches, sents, cached_results(c, prompts, sents))
    res = {}
    for r in rejected.itertuples():
        res[r.sentence_id] = (f"rejected: {r.stage}/{r.category}", str(r.reason))
    for sid, g in (claims.groupby("sentence_id") if len(claims) else []):
        res[sid] = (f"{len(g)} claims", "\n".join(f"[{t}] {x}" for t, x in zip(g.claim_type, g.claim)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--a", default="v1")
    ap.add_argument("--b", default="v2")
    ap.add_argument("--speeches", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    congress = cfg["corpus"]["congress"]
    proc = cfg["paths"]["processed"]
    speeches = pd.read_parquet(proc / f"sample_speeches_c{congress}.parquet")
    sents = pd.read_parquet(proc / f"sample_sentences_c{congress}.parquet")
    if args.speeches:
        keep = list(speeches["speech_id"][: args.speeches])
        speeches, sents = speeches[speeches.speech_id.isin(keep)], sents[sents.speech_id.isin(keep)]
    a, b = outcome(cfg, speeches, sents, args.a), outcome(cfg, speeches, sents, args.b)
    title = dict(zip(speeches.speech_id, speeches.doc_title))
    rows = []
    for r in sents.itertuples():
        oa, ob = a.get(r.sentence_id, ("not run", "")), b.get(r.sentence_id, ("not run", ""))
        rows.append({"sentence_id": r.sentence_id, "doc_title": title.get(r.speech_id), "sentence": r.sentence,
                     f"{args.a}_outcome": oa[0], f"{args.a}_detail": oa[1],
                     f"{args.b}_outcome": ob[0], f"{args.b}_detail": ob[1],
                     "changed": oa != ob})
    df = pd.DataFrame(rows)
    suffix = f"_test{args.speeches}" if args.speeches else ""
    out = cfg["paths"]["outputs"] / f"compare_{args.a}_{args.b}{suffix}.csv"
    df.to_csv(out, index=False)

    def n_claims(col):
        return int(df[col].str.extract(r"^(\d+) claims")[0].astype(float).fillna(0).sum())

    for v in (args.a, args.b):
        oc = df[f"{v}_outcome"]
        print(f"{v}: {n_claims(f'{v}_outcome')} claims from {oc.str.endswith('claims').sum()} sentences; "
              f"rejected at selection {oc.str.startswith('rejected: selection').sum()}, "
              f"disambiguation {oc.str.startswith('rejected: disambiguation').sum()}, "
              f"decomposition {oc.str.startswith('rejected: decomposition').sum()}")
    print(f"{df['changed'].sum()} of {len(df)} sentences changed. Written to {out}")


if __name__ == "__main__":
    main()
