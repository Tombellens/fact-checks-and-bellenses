# Fact-checks and balances: pilot

This pilot tests how well LLMs find and fact-check verifiable claims in US congressional floor speeches (DEMO-LIES, University of Antwerp). It runs end to end on a small sample (about 50 speeches from one Congress) to get real per-claim costs and a first look at output quality.

Code is written and committed on a laptop and run on the workstation. The corpus and all API spend live on the workstation.

## Setup (workstation)

The project uses Python 3.12 (`.python-version`) and exact package versions from `uv.lock`, so every run uses the same dependencies. [uv](https://docs.astral.sh/uv/) installs both without sudo, and the system Python (3.10 on the workstation) is left alone.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once; installs uv into ~/.local/bin
cd ~/projects/fact-checks-and-bellenses
git pull
uv sync --locked --extra dev                       # creates .venv with Python 3.12 from uv.lock
.venv/bin/pytest -q
```

After a dependency change in `pyproject.toml`, run `uv lock` and commit `uv.lock`. Optional extras: `--extra web` (page fetching and date extraction), `--extra kb` (knowledge-base index).

API keys are read from environment variables only, never from files: `ANTHROPIC_API_KEY`, and `EXA_API_KEY` (or `BRAVE_API_KEY`) for the web agent. Set them in your shell, not in this repo.

All settings live in `config.yaml`: paths, Congress, sampling, models, prices, budget and agent settings.

## Stages

| # | Script | API cost | Output |
|---|---|---|---|
| 1 | `scripts/01_build_corpus.py` | none | speeches, stratified sample, sentences, corpus diagnostics |
| 2 | extraction (Claimify: selection, disambiguation, decomposition) | Haiku, Batch API | `outputs/claims.parquet`, `outputs/rejected_sentences.parquet` |
| 3 | agents: web, knowledge base, memory-only | Sonnet | `outputs/verdicts.parquet` |
| 4 | reports and exports | none | `cost_report.md`, `coding_sample.csv`, agreement summary |

Stages 2–4 are not built yet.

### Stage 1: corpus and sample

```bash
.venv/bin/python scripts/01_build_corpus.py                  # Congress and n from config.yaml
.venv/bin/python scripts/01_build_corpus.py --congress 116   # another Congress (add its dates to config)
```

Corpus rules, all set in `config.yaml`:

- **Dates:** a speech belongs to a Congress by its date (the 117th runs from 2021-01-03 to 2023-01-03).
- **Floor speech only:** Extensions of Remarks and Daily Digest pages are excluded.
- **One speech is one speaking turn** (`kind == "speech"`) with a Bioguide ID. Presiding officers and the Clerk have none and are excluded.
- **Speech ID** is `{file id}-item{itemno}` and **sentence ID** is `{speech_id}-s{NNN}`.
- **Party** is taken per Congress from Voteview's member file, which is downloaded on the first run. The Bioguide cache holds each member's *current* party (Manchin shows as Independent), so it is only a flagged fallback (`party_source`). Switches inside a Congress (Sinema, December 2022) are set by date in `config.yaml`. Independents are coded by the party they caucus with, for stratification only.
- **Procedural sentences** (unanimous consent requests, yielding time, quorum calls and so on; rules in `src/fcb/procedural.py`) are flagged and kept out of extraction. They will appear in `rejected_sentences` with stage `procedural`.
- **Sampling:** stratified by chamber × caucus, with a fixed seed. Eligible speeches have 150–1,500 substantive words and at most one speech per member.
- **Diagnostics:** `outputs/corpus_diagnostics_c117.json` counts what was excluded. That includes items the parser left without a speaker (`kind == "Unknown"`), with a separate count of those that address the chair and so are probably speeches whose speaker label was lost.

## Resuming and cost control

- Every paid result is cached on disk under `cache/{stage}/{prompt version}/{model}/`. Rerunning a stage skips finished work and pays nothing for it. A new prompt version or model gets new cache keys, so old results stay comparable.
- Every paid call is logged to `logs/calls.jsonl`: timestamp, stage, model, prompt version, token counts including cache tokens, searches, cost in USD, and claim or sentence ID.
- Scripts that spend money print an estimate first. They refuse a run above $50, unless you pass `--i-approved`, and any run that would take total spend past the $200 cap.
