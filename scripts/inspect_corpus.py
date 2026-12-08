"""Inspect the parsed Congressional Record corpus and the speaker metadata.

Stdlib only, read-only, prints a schema report to stdout. Run on the workstation:

    python3 scripts/inspect_corpus.py > corpus_report.txt

and send back corpus_report.txt. Speech texts are truncated to 300 characters.

Assumes the layout used by parl_corpora/notebooks/build_sentence_corpus.py:
    <CR_DIR>/{year}/CREC-{YYYY-MM-DD}/json/CREC-*.json
Override paths with --cr-dir / --speaker-names / --bioguide.
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import statistics
from glob import glob

P = argparse.ArgumentParser()
P.add_argument("--cr-dir", default="/home/tom/data/us/congressional-record/output")
P.add_argument("--speaker-names", default="/home/tom/data/speaker_names.csv")
P.add_argument("--bioguide", default="/home/tom/data/bioguide_members.json")
P.add_argument("--years", default="2021,2022", help="years to profile (117th Congress = 2021-2022)")
P.add_argument("--seed", type=int, default=117)
args = P.parse_args()
rng = random.Random(args.seed)


def trunc(s, n=300):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + " [...]"


def page_prefix(f):
    m = re.search(r"-(Pg[A-Z])", os.path.basename(f))
    return m.group(1) if m else "other"


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------- layout
section("1. Layout")
years = sorted(y for y in os.listdir(args.cr_dir) if y.isdigit())
print("years present:", years)
for y in years:
    days = glob(os.path.join(args.cr_dir, y, "CREC-*"))
    files = glob(os.path.join(args.cr_dir, y, "CREC-*", "json", "*.json"))
    pref = collections.Counter(
        page_prefix(f) for f in files
    )
    print(f"  {y}: {len(days):4d} daily issues, {len(files):6d} json files, page prefixes {dict(pref)}")
day = sorted(glob(os.path.join(args.cr_dir, args.years.split(",")[0], "CREC-*")))[:1]
if day:
    print("\nexample day dir contents:", day[0])
    for root, dirs, fs in os.walk(day[0]):
        print("  ", os.path.relpath(root, day[0]), "dirs:", dirs[:5], "files:", len(fs), fs[:3])

# ---------------------------------------------------------------- json schema
section("2. JSON schema (profiled years)")
files = []
for y in args.years.split(","):
    files += glob(os.path.join(args.cr_dir, y.strip(), "CREC-*", "json", "*.json"))
print("json files in profiled years:", len(files))
sample = rng.sample(files, min(400, len(files)))
top_keys, header_keys, item_keys, kinds = (collections.Counter() for _ in range(4))
header_vals = collections.defaultdict(collections.Counter)
speech_lens = collections.defaultdict(list)  # by page prefix
speakers = collections.Counter()
examples = collections.defaultdict(list)
for f in sample:
    d = json.load(open(f, encoding="utf-8"))
    top_keys.update(d.keys())
    h = d.get("header", {}) or {}
    header_keys.update(h.keys())
    for k, v in h.items():
        if not isinstance(v, (dict, list)):
            header_vals[k][str(v)[:40]] += 1
    pref = page_prefix(f)
    for it in d.get("content", []) or []:
        item_keys.update(it.keys())
        kinds[it.get("kind")] += 1
        if it.get("kind") == "speech":
            speech_lens[pref].append(len(str(it.get("text", "")).split()))
            speakers[str(it.get("speaker"))] += 1
        if len(examples[(pref, it.get("kind"))]) < 2:
            examples[(pref, it.get("kind"))].append((os.path.basename(f), it))
print("top-level keys:", dict(top_keys))
print("header keys:", dict(header_keys))
for k, c in header_vals.items():
    print(f"  header.{k}: {len(c)} distinct, e.g. {c.most_common(6)}")
print("content item keys:", dict(item_keys))
print("content kinds:", dict(kinds))
print("example top-level non-content fields of one file:")
d = json.load(open(sample[0], encoding="utf-8"))
print("  ", os.path.basename(sample[0]), {k: trunc(v, 120) for k, v in d.items() if k != "content"})

section("3. Speech length (words per 'speech' item) by page prefix")
for p, L in sorted(speech_lens.items()):
    q = statistics.quantiles(L, n=10) if len(L) > 10 else L
    print(f"  {p}: n={len(L)}, median={statistics.median(L):.0f}, deciles={[round(x) for x in q]}, "
          f">=150 words: {sum(x >= 150 for x in L)}, >=300: {sum(x >= 300 for x in L)}")

section("4. Speaker strings (top 25 of sample)")
for s, n in speakers.most_common(25):
    print(f"  {n:5d}  {s!r}")

section("5. Example items (text truncated)")
for (p, k), exs in sorted(examples.items(), key=lambda x: str(x[0])):
    for fn, it in exs:
        print(f"\n[{p} / kind={k}] {fn}")
        print("  ", {kk: (trunc(vv) if kk == "text" else trunc(vv, 100)) for kk, vv in it.items()})

# ---------------------------------------------------------------- speaker metadata
section("6. Speaker metadata: " + args.speaker_names)
if os.path.exists(args.speaker_names):
    with open(args.speaker_names, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        cols = r.fieldnames
        print("columns:", cols)
        us = []
        n = 0
        for row in r:
            n += 1
            if row.get("country") == "US" or row.get("bioguide_id"):
                us.append(row)
        print("rows:", n, " US-looking rows:", len(us))
        for row in rng.sample(us, min(8, len(us))):
            print("  ", {k: trunc(v, 60) for k, v in row.items()})
        filled = collections.Counter(k for row in us for k, v in row.items() if v not in ("", None))
        print("non-empty counts in US rows:", dict(filled))
else:
    print("NOT FOUND")

section("7. Bioguide cache: " + args.bioguide)
if os.path.exists(args.bioguide):
    b = json.load(open(args.bioguide, encoding="utf-8"))
    print("type:", type(b).__name__, "len:", len(b))
    first = b[0] if isinstance(b, list) else next(iter(b.values()))
    print("first record:", trunc(json.dumps(first), 800))
else:
    print("NOT FOUND")

section("8. Other US files in /home/tom/data that may hold speech-level metadata")
for pat in ["/home/tom/data/us/*", "/home/tom/data/*congress*", "/home/tom/data/*us_*",
            "/home/tom/data/analysis/*"]:
    for p in sorted(glob(pat))[:20]:
        try:
            print(f"  {os.path.getsize(p):>14,d}  {p}")
        except OSError:
            pass
