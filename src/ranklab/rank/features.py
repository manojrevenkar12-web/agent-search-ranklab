"""Ranking features for one query's candidates. Names say what each one is; groups are what the ablations drop."""

from __future__ import annotations

import numpy as np

from ..index.signals import Signals
from ..web.truth import wants_number

GROUPS: dict[str, list[str]] = {
    "relevance": ["bm25", "bm25_rank", "dense", "dense_rank", "rrf", "cross", "bm25_gap", "dense_gap", "cross_gap"],
    "freshness": ["log_age", "age_vs_newest_copy", "newest_in_cluster", "age_rank_in_cluster"],
    "duplicates": ["cluster_size", "copies_in_candidates"],
    "source": ["domain_consensus", "domain_agrees_newest", "deviates"],
    "stuffing": ["type_token", "top_term_share", "log_length"],
    "query": ["q_wants_number", "has_number", "q_len"],
}
NAMES = [n for g in GROUPS.values() for n in g]


def matrix(query: str, ids: np.ndarray, raw: dict[str, np.ndarray], sig: Signals, ages: np.ndarray, cross: np.ndarray | None) -> np.ndarray:
    """Rows: candidates; columns: NAMES. Cross-encoder scores are NaN where the tier did not run it."""
    n = len(ids)
    ce = np.full(n, np.nan, dtype=np.float32) if cross is None else cross.astype(np.float32)
    cl = sig.cluster[ids]
    age = ages[ids].astype(np.float32)
    newest_copy: dict[int, float] = {}
    count: dict[int, int] = {}
    for c, a in zip(cl.tolist(), age.tolist(), strict=True):
        newest_copy[c] = min(newest_copy.get(c, a), a)
        count[c] = count.get(c, 0) + 1
    wn = float(wants_number(query))
    cols = {
        "bm25": raw["bm25"], "bm25_rank": raw["bm25_rank"], "dense": raw["dense"], "dense_rank": raw["dense_rank"], "rrf": raw["rrf"], "cross": ce,
        "bm25_gap": raw["bm25"].max() - raw["bm25"], "dense_gap": raw["dense"].max() - raw["dense"],
        "cross_gap": (np.nanmax(ce) - ce) if np.isfinite(ce).any() else ce,
        "log_age": np.log1p(age), "age_vs_newest_copy": age - np.array([newest_copy[c] for c in cl.tolist()]),
        "newest_in_cluster": sig.newest_in_cluster[ids], "age_rank_in_cluster": sig.age_rank_in_cluster[ids],
        "cluster_size": sig.cluster_size[ids], "copies_in_candidates": np.array([count[c] for c in cl.tolist()]),
        "domain_consensus": sig.domain_consensus[ids], "domain_agrees_newest": sig.domain_agrees_newest[ids], "deviates": sig.deviates[ids],
        "type_token": sig.type_token[ids], "top_term_share": sig.top_term_share[ids], "log_length": np.log1p(sig.length[ids]),
        "q_wants_number": np.full(n, wn), "has_number": sig.has_number[ids], "q_len": np.full(n, len(query.split())),
    }  # fmt: skip
    return np.column_stack([np.asarray(cols[k], dtype=np.float32) for k in NAMES])
