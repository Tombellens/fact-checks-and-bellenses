"""Stage 3: fact-checking agents. Writes outputs/verdicts{suffix}.parquet (one row per claim x agent x model).

Rerunning replaces the rows of the agents run this time and keeps the others. Finished claims are
cached and never paid for twice. The knowledge-base agent is not built yet.
The web agent also writes outputs/searches{suffix}.parquet: every page found, shown or dropped, with the reason.

Usage:
  python scripts/03_agents.py --agent memory --claims outputs/claims_test5.parquet --dry-run
  python scripts/03_agents.py --agent memory --claims outputs/claims_test5.parquet
  python scripts/03_agents.py --agent memory                  # outputs/claims.parquet
  python scripts/03_agents.py --agent web --sample 20 --mode sync   # small test, minutes
  python scripts/03_agents.py --agent web                     # all claims, batches (half price)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fcb.agents import AGENTS, checkable_claims, estimate_memory_cost, run_memory, verdict_rows  # noqa: E402
from fcb.search import Searcher, SearchFatal, require_search_key  # noqa: E402
from fcb.web_agent import WebAgent, estimate_web_cost, search_rows  # noqa: E402
from fcb.config import load_config  # noqa: E402
from fcb.costs import require_api_key, check_budget, total_spend  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--agent", choices=AGENTS + ["all"], required=True)
    ap.add_argument("--claims", default=None, help="claims parquet (default outputs/claims.parquet)")
    ap.add_argument("--models", default=None, help="comma-separated; default config models.agents")
    ap.add_argument("--limit", type=int, default=None, help="only the first N claims (testing)")
    ap.add_argument("--sample", type=int, default=None, help="N random claims (fixed seed); output gets suffix _sampleN")
    ap.add_argument("--mode", choices=["batch", "sync"], default="batch", help="web agent: batch is half price, sync is faster")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--i-approved", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg["paths"]["outputs"]
    claims_path = Path(args.claims) if args.claims else out_dir / "claims.parquet"
    claims = checkable_claims(pd.read_parquet(claims_path))
    if args.limit:
        claims = claims.head(args.limit)
    if args.sample:
        claims = claims.sample(min(args.sample, len(claims)), random_state=cfg["sampling"]["seed"]).reset_index(drop=True)
    models = args.models.split(",") if args.models else cfg["models"]["agents"]
    agents = ["memory", "web"] if args.agent == "all" else [args.agent]
    if args.agent == "kb":
        raise SystemExit("The kb agent is not built yet.")
    print(f"{len(claims)} claims to check (duplicates excluded); agents {agents}; models {models}")

    est = sum(estimate_memory_cost(cfg, len(claims), m) if a == "memory" else estimate_web_cost(cfg, len(claims), m, args.mode)
              for a in agents for m in models)
    print(f"Estimated cost: ${est:.2f} (upper bound)")
    if args.dry_run:
        print(f"Dry run: nothing sent. Spent so far: ${total_spend(cfg['paths']['call_log']):.2f}")
        return
    require_api_key()
    if "web" in agents:
        require_search_key(cfg)
    check_budget(cfg, est, args.i_approved)

    if "web" in agents:
        try:
            Searcher(cfg).check()
        except SearchFatal as e:
            raise SystemExit(f"{e} No model calls were made.")

    import anthropic

    client = anthropic.Anthropic()
    poll = cfg["extraction"]["poll_seconds"]
    rows, pages = [], []
    for a in agents:
        for m in models:
            print(f"\n== {a} agent, {m}")
            if a == "memory":
                res = run_memory(client, cfg, claims, m, poll)
            else:
                try:
                    res = WebAgent(client, cfg, m, mode=args.mode, poll_seconds=poll).run(claims)
                except SearchFatal as e:
                    raise SystemExit(f"Stopped: {e} Finished turns are saved; rerun the same command to continue.")
                pages += search_rows(m, res)
            rows += verdict_rows(a, m, res)

    new = pd.DataFrame(rows)
    suffix = claims_path.stem.removeprefix("claims") + (f"_sample{args.sample}" if args.sample else "")
    if pages:
        pg = pd.DataFrame(pages)
        pg.to_parquet(out_dir / f"searches{suffix}.parquet", index=False)
        print("\nPages found: " + pg["drop_reason"].fillna("shown").value_counts().to_string().replace("\n", "; "))
    vpath = out_dir / f"verdicts{suffix}.parquet"
    if vpath.exists():
        old = pd.read_parquet(vpath)
        keep = ~(old["agent"].isin(agents) & old["model"].isin(models))
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_parquet(vpath, index=False)
    summary = new.groupby(["agent", "model", "verdict"], dropna=False).size().unstack(fill_value=0)
    print("\n" + summary.to_string())
    cost = new.groupby(["agent", "model"])["cost_usd"].agg(["sum", "mean"]).rename(columns={"sum": "total_usd", "mean": "per_claim_usd"})
    print("\n" + cost.to_string())
    print(f"\nWritten to {vpath}. Total spend so far: ${total_spend(cfg['paths']['call_log']):.4f}")


if __name__ == "__main__":
    main()
