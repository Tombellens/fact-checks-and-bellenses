"""Stage 1: read one Congress, filter procedural speech, draw the stratified sample, split sentences.

No API calls; free to rerun. Outputs (in data/processed/ unless noted):
  speeches_c{N}.parquet            every floor speech with a Bioguide ID
  sample_speeches_c{N}.parquet     the stratified sample
  sample_sentences_c{N}.parquet    sentences of sampled speeches, procedural ones flagged
  outputs/corpus_diagnostics_c{N}.json   counts of what was excluded and why
  outputs/sampling_table_c{N}.csv        eligible and sampled speeches per stratum

Usage:
  python scripts/01_build_corpus.py                 # congress and sample size from config.yaml
  python scripts/01_build_corpus.py --congress 116 --n 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from fcb.config import congress_window, load_config  # noqa: E402
from fcb.corpus import load_speeches, split_sentences, substantive_words  # noqa: E402
from fcb.sampling import stratified_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--congress", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="number of speeches (overrides config)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    congress = args.congress or cfg["corpus"]["congress"]
    if args.n:
        cfg["sampling"]["n_speeches"] = args.n
    if args.seed is not None:
        cfg["sampling"]["seed"] = args.seed
    start, end = congress_window(cfg, congress)
    out_dir: Path = cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["outputs"].mkdir(parents=True, exist_ok=True)

    print(f"Congress {congress}: {start} to {end} (end exclusive)")
    speeches, diag = load_speeches(cfg, start, end, congress)
    print(f"  {len(speeches):,} floor speeches with a Bioguide ID")

    # Substantive length needs sentence splitting; only speeches that could reach min_words are split.
    min_w = cfg["sampling"]["min_words"]
    speeches["n_words_substantive"] = pd.NA
    cand = speeches.index[speeches["n_words"] >= min_w]
    for i in tqdm(cand, desc="splitting candidate speeches"):
        sents = split_sentences(speeches.loc[i].to_dict())
        speeches.at[i, "n_words_substantive"] = substantive_words(sents)
    speeches["n_words_substantive"] = speeches["n_words_substantive"].astype("Int64")
    speeches.to_parquet(out_dir / f"speeches_c{congress}.parquet", index=False)

    sample, table = stratified_sample(speeches, cfg["sampling"])
    sample.to_parquet(out_dir / f"sample_speeches_c{congress}.parquet", index=False)
    table.to_csv(cfg["paths"]["outputs"] / f"sampling_table_c{congress}.csv", index=False)

    sents = pd.DataFrame([s for _, sp in sample.iterrows() for s in split_sentences(sp.to_dict())])
    sents.to_parquet(out_dir / f"sample_sentences_c{congress}.parquet", index=False)

    diag.update({
        "congress": congress,
        "window": [start, end],
        "speeches_ge_min_words_raw": int(len(cand)),
        "speeches_eligible": int(((speeches["n_words_substantive"] >= min_w)
                                  & (speeches["n_words_substantive"] <= cfg["sampling"]["max_words"])).sum()),
        "sample_speeches": int(len(sample)),
        "sample_sentences": int(len(sents)),
        "sample_sentences_procedural": int(sents["procedural_rule"].notna().sum()) if len(sents) else 0,
        "sampling": cfg["sampling"],
    })
    with open(cfg["paths"]["outputs"] / f"corpus_diagnostics_c{congress}.json", "w") as fh:
        json.dump(diag, fh, indent=2, default=str)

    rb = speeches.dropna(subset=["related_bills_raw"])
    diag["speeches_with_related_bills"] = int(len(rb))
    diag["sample_with_related_bills"] = int(sample["related_bills"].notna().sum())
    print("\nrelated_bills, raw and formatted (check the formatter):")
    for r in rb.drop_duplicates("doc_id").head(3).itertuples():
        print(f"  {r.related_bills_raw[:200]}\n    -> {r.related_bills}")

    print("\nSampling table:")
    print(table.to_string(index=False))
    print("\nDiagnostics:")
    for k, v in diag.items():
        if k != "sampling":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
