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
| 2 | `scripts/02_extract.py` (Claimify: selection, disambiguation, decomposition) | Haiku, Batch API | `outputs/claims.parquet`, `outputs/rejected_sentences.parquet` |
| 3 | agents: web, knowledge base, memory-only | Sonnet | `outputs/verdicts.parquet` |
| 4 | reports and exports | none | `cost_report.md`, `coding_sample.csv`, agreement summary |

Stages 3–4 are not built yet.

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

### Stage 2: claim extraction

```bash
.venv/bin/python scripts/02_extract.py --speeches 5 --dry-run   # cost estimate only
.venv/bin/python scripts/02_extract.py --speeches 5             # test on 5 speeches -> outputs/*_test5.*
.venv/bin/python scripts/02_extract.py                          # whole sample
```

- **Three prompts, one per Claimify stage,** in `prompts/`. The current set is `selection_v4`, `disambiguation_v4` and `decomposition_v4`; earlier versions are kept for comparison. Each stage runs as one Message Batch on sentences that passed the previous stage. To change a prompt, copy it to a new version (`selection_v5.md`) and set it in `config.yaml`, so old results stay cached under the old version.
- **Deduplication within each speech** (`dedup_v1`): one call per speech with two or more claims groups claims that repeat the same checkable fact. Duplicates stay in `claims.parquet`, with `duplicate_of` pointing to the kept claim. Only claims with an empty `duplicate_of` go to the agents.
- **Comparing prompt versions** uses cached results only, at no cost: `scripts/compare_prompt_versions.py --a v3 --b v4 --speeches 5` writes `outputs/compare_v3_v4_test5.csv`.
- **Model input:** the full speech with sentence IDs, the date, chamber, speaker name, state and district, the Record section title, and the bills GPO linked to the section (`related_bills`). The speaker's party is not shown, so claims don't carry party labels to the agents.
- **Outputs:**
  - `claims.parquet`: `claim_id` = `{sentence_id}-cNN`, with claim type, attribution (speaker asserts or reported speech), time reference, the source span in the original sentence, and every intermediate rewrite.
  - `rejected_sentences.parquet`: every sentence that did not produce a claim, with the stage (`procedural`, `selection`, `disambiguation`, `decomposition`), category and reason.
  - `inspect_claims.csv` and `inspect_rejected.csv`: short versions for reading.
- **Failures:** each output is validated against a pydantic schema (`src/fcb/schemas.py`) and consistency checks. A failure is retried once, then recorded as `failed` with the error.

## Resuming and cost control

- Every paid result is cached on disk under `cache/{stage}/{prompt version}/{model}/`. Rerunning a stage skips finished work and pays nothing for it. A new prompt version or model gets new cache keys, so old results stay comparable.
- Each cached result also stores a hash of the exact request (prompt, speech context, task, effort, max_tokens, schema). If anything in the request changes, for example after rebuilding the corpus, that item is sent again rather than reusing a stale answer.
- Claims containing a full date (YYYY-MM-DD) after the speech date are flagged (`flag_future_year`) and not sent to the agents.
- Every paid call is logged to `logs/calls.jsonl`: timestamp, stage, model, prompt version, token counts including cache tokens, searches, cost in USD, and claim or sentence ID.
- Scripts that spend money print an estimate first. They refuse a run above $50, unless you pass `--i-approved`, and any run that would take total spend past the $200 cap.

## Stage 3: fact-checking agents (in progress)

All agents share one instruction file (`prompts/agent_base_v2.md`) plus a short section on their evidence source (`agent_memory_v1.md`, ...), one input format (claim, type, period, attribution, speech date, chamber, original sentence; no party) and one output schema: `verdict` (true / false / insufficient_evidence), a `misleading` flag with reason (only for true claims), `evidence` (source, title, date, quote) and a 2–4 sentence `motivation`. Only canonical claims (empty `duplicate_of`) are checked. Each agent runs once per model in `models.agents` (Sonnet 5.5 and Haiku 5.5).

Built so far: the memory-only agent and the web agent. The knowledge-base agent is not built yet.

```bash
.venv/bin/python scripts/03_agents.py --agent memory --claims outputs/claims_test5.parquet --dry-run
.venv/bin/python scripts/03_agents.py --agent memory --claims outputs/claims_test5.parquet
```

Writes `outputs/verdicts{suffix}.parquet`, one row per claim × agent × model, with tokens and cost.

### Web agent

`--agent web` gives the model one tool, `search`, with at most 3 searches per claim. The search backend is Brave (LLM Context, `BRAVE_API_KEY`) or Exa (`EXA_API_KEY`), set by `web_agent.search_backend`. Brave's standard terms (section 3b) forbid storing results and using them to evaluate AI models, so the Brave backend only runs once `web_agent.brave_storage_permission` is set to true, after written permission. Before the model sees a page:

- fact-check sites and pages are dropped (`web_agent.blocked_domains`, or "fact check" in the title or URL);
- pages published on or after the speech date, and undated pages, are dropped;
- pages that say they were updated on or after the speech date are dropped;
- Wikipedia pages are replaced by their last revision before the speech date. Wikimedia's [robot policy](https://w.wiki/4wJS) asks for contact details, so this only works if you set `WIKIMEDIA_CONTACT` (an email address or project URL, sent to Wikimedia with each request). Without it, Wikipedia pages are dropped.

`outputs/searches{suffix}.parquet` lists every page found, shown or dropped, with the reason. `sources_seen` and `quotes_found` in the verdicts count the cited sources that were really shown, and the quotes that really occur in the shown passage.

**Known limit:** a page that was changed later without saying so passes the filter. With Brave, only the returned passages are scanned for update dates; with Exa, the first part of the page.

```bash
.venv/bin/python scripts/03_agents.py --agent web --sample 20 --mode sync
.venv/bin/python scripts/03_agents.py --agent web
```

`--mode batch` (the default) sends each round as one Message Batch at half the token price; `--mode sync` is faster and meant for small tests. An interrupted run continues where it stopped. `cost_usd` per claim counts searches at list price even when they came from the cache; `logs/calls.jsonl` has the money actually spent.
