"""Per-query outcomes for one ranked list. The headline is what an agent reading the top k would take as the
answer: the first page that states a value for the fact asked about."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Outcome:
    grounded: bool  # the first value-stating page in the top k states the current value
    current: bool  # a current page is in the top k
    conflict: bool  # a stale or corrupted page is in the top k
    first_state: int  # rank of the first value-stating page (-1: none in the top k)
    ndcg: float  # at 10, grades 3/1/0, stale pages count 0
    rr: float  # reciprocal rank of the first current page (within the list)
    dup_share: float  # top-10 slots taken by a page whose near-duplicate cluster already appeared
    spam_share: float  # top-10 slots taken by keyword-stuffed pages


def ndcg(grades: np.ndarray, ideal: np.ndarray, k: int = 10) -> float:
    disc = 1 / np.log2(np.arange(2, k + 2))
    g = (2.0 ** grades[:k].astype(float) - 1) @ disc[: min(k, len(grades))]
    best = np.sort(ideal)[::-1][:k]
    i = (2.0 ** best.astype(float) - 1) @ disc[: len(best)]
    return float(g / i) if i > 0 else 0.0


def outcome(grades: np.ndarray, conflict: np.ndarray, clusters: np.ndarray, spam: np.ndarray, ideal: np.ndarray, k: int = 5) -> Outcome:
    states = (grades == 3) | conflict
    first = int(np.argmax(states[:k])) if states[:k].any() else -1
    cur = np.flatnonzero(grades == 3)
    seen: set[int] = set()
    dup = 0
    for c in clusters[:10]:
        dup += int(c) in seen
        seen.add(int(c))
    top = min(10, len(grades))
    return Outcome(
        grounded=first >= 0 and grades[first] == 3, current=bool((grades[:k] == 3).any()), conflict=bool(conflict[:k].any()), first_state=first,
        ndcg=ndcg(grades, ideal), rr=float(1 / (cur[0] + 1)) if len(cur) else 0.0, dup_share=dup / max(1, top), spam_share=float(spam[:10].mean()) if top else 0.0,
    )  # fmt: skip


def paired_bootstrap(a: np.ndarray, b: np.ndarray, seed: int, n: int = 2000) -> tuple[float, float, float]:
    """Mean of b - a and its 95% interval, resampling queries."""
    diff = b.astype(float) - a.astype(float)
    g = np.random.default_rng(seed)
    means = diff[g.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
