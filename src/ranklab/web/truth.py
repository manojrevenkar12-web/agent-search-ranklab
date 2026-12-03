"""Query splits and relevance truth. Truth comes from provenance: a page answers a question only if it was
copied from the question's paragraph and still states the current answer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import numpy as np

from .. import config
from ..data.squad import Question, load
from .world import NUM, Doc, World, build, rng

CURRENT, TOPICAL, NONE = 3, 1, 0
WANTS_NUMBER = re.compile(r"^(how (many|much|long|old|far|large|big|tall|high)|when|what (year|date|percentage|number|age)|in what year|which year)\b", re.I)


@dataclass(frozen=True)
class Query:
    qid: str
    text: str
    pid: str
    article: str
    answers: tuple[str, ...]
    numeric: bool  # an answer contains a number
    changed: bool  # one of those numbers is a fact that changed: stale copies exist


def to_query(q: Question, w: World) -> Query:
    nums = {n for a in q.answers for n in NUM.findall(a)}
    return Query(q.qid, q.text, q.pid, q.article, q.answers, bool(nums), any((q.pid, n) in w.changes for n in nums))


def wants_number(text: str) -> bool:
    """Read from the question alone, the way a ranker would see it."""
    return bool(WANTS_NUMBER.search(text.strip()))


@cache
def splits() -> dict[str, list[Query]]:
    c = config.load("data")
    w = build()
    _, qs = load()
    n = c["queries"]
    train = [q for q in qs if q.article.startswith("train/")]
    dev_arts = sorted({q.article for q in qs if q.article.startswith("dev/")})
    g = rng(int(c["split_seed"]), "articles")
    order = [dev_arts[i] for i in g.permutation(len(dev_arts))]
    cut = int(round(len(order) * (1 - float(c["heldout_share"]))))
    dev_set, held_set = set(order[:cut]), set(order[cut:])

    def sample(pool: list[Question], k: int, tag: str) -> list[Question]:
        idx = rng(int(c["split_seed"]), tag).permutation(len(pool))[:k]
        return [pool[int(i)] for i in sorted(idx)]

    tr = sample(train, int(n["train_cross"]) + int(n["train_ltr"]), "train")
    perm = rng(int(c["split_seed"]), "train-split").permutation(len(tr))
    cross = [tr[int(i)] for i in perm[: int(n["train_cross"])]]
    ltr = [tr[int(i)] for i in perm[int(n["train_cross"]) :]]
    out = {
        "train_cross": cross,
        "train_ltr": ltr,
        "dev": sample([q for q in qs if q.article in dev_set], int(n["dev"]), "dev"),
        "heldout": sample([q for q in qs if q.article in held_set], int(n["heldout"]), "heldout"),
    }
    return {k: [to_query(q, w) for q in v] for k, v in out.items()}


def contains_answer(q: Query, text: str) -> bool:
    low = text.lower()
    return any(a.lower() in low for a in q.answers)


def grade(q: Query, d: Doc) -> tuple[int, bool]:
    """(grade, conflicting): conflicting means the page was copied from the question's paragraph but states a
    different value for the answer, stale or corrupted, so an agent reading it first answers wrongly."""
    if d.source != q.pid:
        return (TOPICAL if d.article == q.article and d.kind != "spam" else NONE), False
    if contains_answer(q, d.text):
        return CURRENT, False
    nums = {n for a in q.answers for n in NUM.findall(a)}
    return TOPICAL, bool(nums & set(d.altered))


def naive_label(q: Query, d: Doc) -> bool:
    """What a string-match eval would call answer-bearing."""
    return contains_answer(q, d.text)


def labels(q: Query, dids: list[int], w: World) -> tuple[np.ndarray, np.ndarray]:
    gc = [grade(q, w.docs[i]) for i in dids]
    return np.array([x[0] for x in gc], dtype=np.int8), np.array([x[1] for x in gc], dtype=bool)
