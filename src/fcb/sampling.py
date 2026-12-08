"""Stratified, seeded sample of speeches."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def allocate(n: int, cells: list[tuple], sizes: dict[tuple, int]) -> dict[tuple, int]:
    """Equal allocation across cells, capped by cell size; leftovers go to the largest cells."""
    alloc = {c: 0 for c in cells}
    remaining = n
    open_cells = [c for c in cells if sizes[c] > 0]
    while remaining > 0 and open_cells:
        share = max(1, remaining // len(open_cells))
        for c in sorted(open_cells, key=lambda c: (-sizes[c], str(c))):
            take = min(share, sizes[c] - alloc[c], remaining)
            alloc[c] += take
            remaining -= take
            if remaining == 0:
                break
        open_cells = [c for c in open_cells if alloc[c] < sizes[c]]
    return alloc


def stratified_sample(df: pd.DataFrame, scfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (sample, allocation table). Eligibility: substantive words in [min_words, max_words]."""
    strata = scfg["strata"]
    elig = df[(df["n_words_substantive"] >= scfg["min_words"]) & (df["n_words_substantive"] <= scfg["max_words"])]
    elig = elig.dropna(subset=strata)
    rng = np.random.default_rng(scfg["seed"])
    # One random speech per speaker first (max_per_speaker), so no member dominates a cell.
    k = scfg.get("max_per_speaker")
    if k:
        elig = (elig.assign(_r=rng.random(len(elig)))
                    .sort_values(["bioguide_id", "_r"])
                    .groupby("bioguide_id", group_keys=False).head(k)
                    .drop(columns="_r"))
    groups = {key: g for key, g in elig.groupby(strata)}
    cells = sorted(groups)
    sizes = {c: len(groups[c]) for c in cells}
    alloc = allocate(scfg["n_speeches"], cells, sizes)
    parts = []
    for c in cells:
        g = groups[c].sort_values("speech_id")  # fixed order before drawing, so the seed alone decides
        if alloc[c]:
            idx = rng.choice(len(g), size=alloc[c], replace=False)
            parts.append(g.iloc[np.sort(idx)])
    sample = pd.concat(parts).reset_index(drop=True) if parts else elig.head(0)
    table = pd.DataFrame(
        [{**dict(zip(strata, c if isinstance(c, tuple) else (c,))), "eligible": sizes[c], "sampled": alloc[c]} for c in cells]
    )
    return sample, table
