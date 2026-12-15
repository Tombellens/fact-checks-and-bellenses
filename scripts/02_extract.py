"""Stage 2: Claimify claim extraction (selection -> disambiguation -> decomposition) on the Batch API.

Reads the stage 1 sample. Writes outputs/claims.parquet and outputs/rejected_sentences.parquet,
plus inspection files outputs/inspect_claims.csv and outputs/inspect_rejected.csv.

Resumable: finished sentences are cached; submitted batches are remembered and collected on
rerun, never resubmitted. Interrupt with Ctrl-C at any time and run the same command again.

Usage:
  python scripts/02_extract.py --speeches 5 --dry-run     # estimate only, no API calls
  python scripts/02_extract.py --speeches 5               # test run on the first 5 sampled speeches
  python scripts/02_extract.py                            # whole sample
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fcb.config import load_config  # noqa: E402
from fcb.costs import require_api_key, check_budget, total_spend  # noqa: E402
from fcb.extraction import (STAGES, apply_dedup, assemble, build_dedup_items, build_items,  # noqa: E402
                            estimate_cost, run_dedup, run_stage)

# Assumed output tokens per request (JSON plus thinking) for the estimate; replaced by real figures after the test run.
OUT_TOKENS = {"selection": 400, "disambiguation": 800, "decomposition": 900}
# Share of sentences assumed to reach each stage, for estimating later stages before earlier ones have run.
PASS_RATE = {"selection": 1.0, "disambiguation": 0.6, "decomposition": 0.5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--congress", type=int, default=None)
    ap.add_argument("--speeches", type=int, default=None, help="only the first N sampled speeches (testing)")
    ap.add_argument("--stage", choices=STAGES + ["all"], default="all")
    ap.add_argument("--dry-run", action="store_true", help="build requests and estimate cost, call nothing")
    ap.add_argument("--i-approved", action="store_true", help="allow a run estimated above the ask threshold")
    args = ap.parse_args()

    cfg = load_config(args.config)
    congress = args.congress or cfg["corpus"]["congress"]
    proc = cfg["paths"]["processed"]
    speeches = pd.read_parquet(proc / f"sample_speeches_c{congress}.parquet")
    sents = pd.read_parquet(proc / f"sample_sentences_c{congress}.parquet")
    if args.speeches:
        keep = list(speeches["speech_id"][: args.speeches])
        speeches = speeches[speeches.speech_id.isin(keep)]
        sents = sents[sents.speech_id.isin(keep)]
    print(f"{len(speeches)} speeches, {len(sents)} sentences "
          f"({sents['procedural_rule'].notna().sum()} procedural, skipped)")

    # Estimate the whole requested run before spending anything.
    sel_items = build_items("selection", cfg, speeches, sents, None)
    est = sum(estimate_cost(cfg, sel_items, OUT_TOKENS[s]) * PASS_RATE[s] for s in STAGES)
    print(f"Estimated cost of all three stages: ${est:.2f} (upper bound; prompt caching will lower it)")
    if args.dry_run:
        print(f"Dry run: nothing sent. Spent so far: ${total_spend(cfg['paths']['call_log']):.2f}")
        return
    require_api_key()
    check_budget(cfg, est, args.i_approved)

    import anthropic  # imported here so --dry-run works without an API key

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    stages = STAGES if args.stage == "all" else STAGES[: STAGES.index(args.stage) + 1]
    results: dict[str, dict] = {s: {} for s in STAGES}
    for stage in stages:
        items = build_items(stage, cfg, speeches, sents, results.get(STAGES[STAGES.index(stage) - 1]) if stage != "selection" else None)
        print(f"\n== {stage}: {len(items)} sentences")
        results[stage] = run_stage(stage, client, cfg, items, cfg["extraction"]["poll_seconds"])

    claims, rejected = assemble(cfg, speeches, sents, results)
    if args.stage == "all" and len(claims):
        dedup_items = build_dedup_items(cfg, speeches, sents, claims)
        print(f"\n== deduplication: {len(dedup_items)} speeches with 2+ claims")
        claims = apply_dedup(claims, run_dedup(client, cfg, dedup_items, cfg["extraction"]["poll_seconds"]))
    out = cfg["paths"]["outputs"]
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if not args.speeches else f"_test{args.speeches}"
    claims.to_parquet(out / f"claims{suffix}.parquet", index=False)
    rejected.to_parquet(out / f"rejected_sentences{suffix}.parquet", index=False)
    if len(claims):
        claims[["claim_id", "claim_type", "attribution", "duplicate_of", "flag_future_year", "claim", "sentence"]].to_csv(out / f"inspect_claims{suffix}.csv", index=False)
    if len(rejected):
        rejected[["sentence_id", "stage", "category", "reason", "sentence"]].to_csv(out / f"inspect_rejected{suffix}.csv", index=False)

    n_in = int(sents["procedural_rule"].isna().sum())
    if "duplicate_of" in claims:
        print(f"Duplicates within speeches: {claims['duplicate_of'].notna().sum()} "
              f"-> {claims['duplicate_of'].isna().sum()} unique claims go to the agents")
    print(f"\nClaims: {len(claims)} from {claims['sentence_id'].nunique() if len(claims) else 0} sentences "
          f"({len(claims) / max(n_in, 1):.2f} claims per non-procedural sentence)")
    if len(claims) and claims["flag_future_year"].any():
        print(f"Claims with a date after the speech date (extraction error, not sent to agents): "
              f"{int(claims['flag_future_year'].sum())}")
        for c in claims.loc[claims["flag_future_year"], "claim"].head(5):
            print(f"  - {c}")
    if len(rejected):
        print("Rejected sentences by stage:\n" + rejected.groupby(["stage", "category"]).size().to_string())
    if len(claims):
        print("Claims by type:\n" + claims["claim_type"].value_counts().to_string())
    print(f"\nTotal spend so far: ${total_spend(cfg['paths']['call_log']):.4f}")


if __name__ == "__main__":
    main()
