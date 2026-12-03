"""Index-time signals, computed from the pages alone, never from labels:
- near-duplicate clusters (MinHash over word 5-grams, banded LSH, Jaccard check);
- domain consensus: how often a domain's pages agree on numbers with the other copies of the same text;
- page statistics that keyword stuffing changes (type-token ratio, top-term share)."""

from __future__ import annotations

import re
import zlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .text import words

NUM = re.compile(r"\d[\d,.]*\d|\d")
P = (1 << 61) - 1


@dataclass
class Signals:
    cluster: np.ndarray  # cluster id per page
    cluster_size: np.ndarray
    newest_in_cluster: np.ndarray  # 1 if no page in the cluster is newer
    age_rank_in_cluster: np.ndarray  # 0 = newest
    deviates: np.ndarray  # page states a number most of its copies do not
    domain_consensus: np.ndarray  # per page: its domain's smoothed rate of agreeing with the majority of copies
    domain_agrees_newest: np.ndarray  # per page: its domain's smoothed rate of agreeing with the newest copy
    type_token: np.ndarray
    top_term_share: np.ndarray
    has_number: np.ndarray
    length: np.ndarray


def _shingles(text: str, n: int = 5) -> set[int]:
    w = words(text)
    return {zlib.crc32(" ".join(w[i : i + n]).encode()) for i in range(max(1, len(w) - n + 1))}


def minhash_clusters(texts: list[str], perms: int = 64, bands: int = 32, threshold: float = 0.5, seed: int = 0) -> np.ndarray:
    g = np.random.default_rng(seed)
    a = g.integers(1, P, perms, dtype=np.int64)
    b = g.integers(0, P, perms, dtype=np.int64)
    sh = [np.fromiter(_shingles(t), dtype=np.int64) for t in texts]
    sig = np.empty((len(texts), perms), dtype=np.int64)
    for i, s in enumerate(sh):
        sig[i] = ((s[:, None] * a[None, :] + b[None, :]) % P).min(axis=0)
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows = perms // bands
    sets = [set(s.tolist()) for s in sh]
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i in range(len(texts)):
            buckets.setdefault(sig[i, band * rows : (band + 1) * rows].tobytes(), []).append(i)
        for members in buckets.values():
            for j in members[1:]:
                i = members[0]
                ri, rj = find(i), find(j)
                if ri == rj:
                    continue
                inter = len(sets[i] & sets[j])
                if inter / max(1, min(len(sets[i]), len(sets[j]))) >= threshold:  # overlap: an excerpt matches its source
                    parent[rj] = ri
    roots = np.array([find(i) for i in range(len(texts))])
    _, ids = np.unique(roots, return_inverse=True)
    return ids


SENT = re.compile(r"(?<=[.!?])\s+")


def _sentence_numbers(text: str) -> dict[str, tuple[str, ...]]:
    out = {}
    for sent in SENT.split(text):
        found = tuple(NUM.findall(sent))
        if found:
            out[NUM.sub("#", sent.strip().lower())] = found
    return out


def compute(texts: list[str], domains: list[str], ages: list[int], seed: int = 0) -> Signals:
    n = len(texts)
    cl = minhash_clusters(texts, seed=seed)
    size = np.bincount(cl)[cl]
    age = np.array(ages)
    newest = np.zeros(n, dtype=np.int8)
    rank = np.zeros(n, dtype=np.int32)
    deviates = np.zeros(n, dtype=np.int8)
    members: dict[int, list[int]] = {}
    for i, c in enumerate(cl):
        members.setdefault(int(c), []).append(i)
    # Copies disagree when the same sentence, with digits masked, carries different numbers. Within a cluster the
    # pages holding the less common version of such a sentence deviate; dropped sentences are not disagreement.
    variants = [_sentence_numbers(t) for t in texts]
    agree, seen = Counter[str](), Counter[str]()
    agree_new, seen_new = Counter[str](), Counter[str]()
    for m in members.values():
        order = sorted(m, key=lambda i: age[i])
        for r, i in enumerate(order):
            rank[i] = r
        newest[order[0]] = 1
        if len(m) < 2:
            continue
        votes: dict[str, Counter[tuple[str, ...]]] = {}
        for i in m:
            for key, val in variants[i].items():
                votes.setdefault(key, Counter())[val] += 1
        for i in m:
            dev = False
            compared = False
            for key, val in variants[i].items():
                v = votes[key]
                if len(v) > 1:
                    compared = True
                    most = max(v.values())
                    dev |= v[val] < most
            if compared:
                deviates[i] = int(dev)
                seen[domains[i]] += 1
                agree[domains[i]] += int(not dev)
        ref = variants[order[0]]
        for i in order[1:]:
            shared = [k for k in variants[i] if k in ref]
            if shared:
                seen_new[domains[i]] += 1
                agree_new[domains[i]] += int(all(variants[i][k] == ref[k] for k in shared))
    consensus = np.array([(1 + agree[d]) / (2 + seen[d]) for d in domains], dtype=np.float32)
    newest_agree = np.array([(1 + agree_new[d]) / (2 + seen_new[d]) for d in domains], dtype=np.float32)
    tt = np.zeros(n, dtype=np.float32)
    top = np.zeros(n, dtype=np.float32)
    for i, t in enumerate(texts):
        w = words(t)
        c = Counter(w)
        tt[i] = len(c) / max(1, len(w))
        top[i] = (max(c.values()) / len(w)) if w else 0.0
    return Signals(cl, size, newest, rank, deviates, consensus, newest_agree, tt, top, np.array([bool(NUM.search(t)) for t in texts], dtype=np.int8), np.array([len(t) for t in texts]))
