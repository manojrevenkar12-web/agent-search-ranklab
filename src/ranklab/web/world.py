"""A simulated web around SQuAD's real paragraphs, with its own truth.

Every real paragraph is published by the encyclopedia, which is always current. Around it:
- mirrors copy it at some date, sometimes dropping a sentence; sloppy mirrors also corrupt numbers;
- some numeric facts changed at a known date: any copy made before that date states the old value;
- news pages written before a change survive as excerpts with the old value;
- spam pages stuff an article's words without its facts.
Truth is provenance: which paragraph a page came from, and which numbers it altered."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from .. import config
from ..data.squad import Paragraph, Question, load

NUM = re.compile(r"\d[\d,.]*\d|\d")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def rng(*parts: object) -> np.random.Generator:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


@dataclass
class Doc:
    did: int
    url: str
    domain: str
    kind: str  # reference | mirror | stale | spam
    article: str
    source: str | None  # paragraph id it was copied from (None for spam)
    text: str
    age: int  # days before `today`
    altered: dict[str, str] = field(default_factory=dict)  # original number -> number on this page


@dataclass
class World:
    docs: list[Doc]
    paragraphs: dict[str, Paragraph]
    by_source: dict[str, list[int]]
    changes: dict[tuple[str, str], int]  # (paragraph id, number) -> days ago the fact changed
    sloppy: set[str]


def sentences(text: str) -> list[str]:
    return [s for s in SENT.split(text) if s.strip()]


def alter_number(s: str, g: np.random.Generator) -> str:
    """A plausible different value for a number written as in the text."""
    digits = s.replace(",", "")
    try:
        v = float(digits)
    except ValueError:
        return s
    if re.fullmatch(r"1\d{3}|20\d{2}", digits):
        return str(int(v) - int(g.integers(1, 12)))
    if "." in digits:
        dec = len(digits.split(".")[1])
        out = f"{v * g.uniform(0.6, 0.95):.{dec}f}"
    else:
        n = int(v)
        m = max(0, int(round(n * g.uniform(0.6, 0.95))))
        if m == n:
            m = n + 1 if n < 3 else n - 1
        out = f"{m:,}" if "," in s else str(m)
    return out if out != s else s + "1"


def replace_numbers(text: str, mapping: dict[str, str]) -> str:
    for old in sorted(mapping, key=len, reverse=True):
        text = re.sub(rf"(?<![\d,.]){re.escape(old)}(?![\d,]|\.\d)", mapping[old], text)
    return text


def answer_numbers(qs: list[Question]) -> list[str]:
    seen: dict[str, None] = {}
    for q in qs:
        for a in q.answers:
            for m in NUM.findall(a):
                seen[m] = None
    return list(seen)


def _spam(article: str, paras: list[Paragraph], k: int, g: np.random.Generator) -> str:
    words = [w for p in paras for w in re.findall(r"[^\W\d_]{4,}", p.text.lower())]
    vals, counts = np.unique(words, return_counts=True)
    top = list(vals[np.argsort(-counts)][:20])
    title = article.split("/", 1)[1]
    picks = [sentences(paras[int(g.integers(len(paras)))].text) for _ in range(3)]
    body = []
    for sents in picks:
        if not sents:
            continue
        s = sents[int(g.integers(len(sents)))]
        s = re.sub(r"\d[\d,.]*", "", s)  # no numbers
        s = " ".join(w for i, w in enumerate(s.split()) if i == 0 or not w[:1].isupper())  # no names
        body.append(s)
    stuffed = " ".join(str(top[int(i)]) for i in g.integers(0, len(top), 25))
    return f"{title}: the complete {title} guide {k + 1}. {' '.join(body)} Top {title} facts: {stuffed}. Read more about {title} {' '.join(top[:6])}."


@cache
def build() -> World:
    c = config.load("web")
    seed = int(c["seed"])
    paras, qs = load()
    by_para: dict[str, list[Question]] = {}
    for q in qs:
        by_para.setdefault(q.pid, []).append(q)
    g0 = rng(seed, "domains")
    nd = c["domains"]
    mirrors = [f"site-{i:03d}.example" for i in range(int(nd["mirror"]))]
    news = [f"news-{i:03d}.example" for i in range(int(nd["news"]))]
    spam = [f"page-{i:03d}.example" for i in range(int(nd["spam"]))]
    sloppy = {d for d in mirrors if g0.random() < float(c["sloppy_mirror_share"])}
    docs: list[Doc] = []
    by_source: dict[str, list[int]] = {}
    changes: dict[tuple[str, str], int] = {}

    def add(**kw: object) -> None:
        d = Doc(did=len(docs), **kw)  # type: ignore[arg-type]
        docs.append(d)
        if d.source:
            by_source.setdefault(d.source, []).append(d.did)

    for p in paras:
        g = rng(seed, "para", p.pid)
        nums = [n for n in answer_numbers(by_para.get(p.pid, [])) if NUM.search(p.text) and n in p.text]
        for n in nums:
            if g.random() < float(c["time_sensitive_share"]):
                changes[(p.pid, n)] = int(g.integers(*c["change_age_days"]))
        old = {n: alter_number(n, rng(seed, "old", p.pid, n)) for (pid, n) in changes if pid == p.pid}
        slug = re.sub(r"[^a-z0-9]+", "-", p.article.split("/", 1)[1].lower()).strip("-")
        idx = p.pid.rsplit("/", 1)[1]
        add(url=f"https://{c['reference_domain']}/{slug}#{idx}", domain=str(c["reference_domain"]), kind="reference", article=p.article,
            source=p.pid, text=p.text, age=int(g.integers(*c["reference_age_days"])))  # fmt: skip

        def stale_map(age: int, old: dict[str, str] = old, pid: str = p.pid) -> dict[str, str]:
            return {n: old[n] for n in old if age > changes[(pid, n)]}

        for _ in range(int(g.choice(len(c["mirrors_per_paragraph"]), p=c["mirrors_per_paragraph"]))):
            dom = mirrors[int(g.integers(len(mirrors)))]
            age = int(g.integers(*c["mirror_age_days"]))
            sents = sentences(p.text)
            if len(sents) > 2 and g.random() < float(c["mirror_drop_sentence"]):
                sents.pop(int(g.integers(len(sents))))
            text = " ".join(sents)
            alt = stale_map(age)
            if dom in sloppy and g.random() < float(c["sloppy_error_rate"]):
                found = [n for n in NUM.findall(text) if n not in alt]
                if found:
                    n = found[int(g.integers(len(found)))]
                    alt[n] = alter_number(n, rng(seed, "error", p.pid, dom, n))
            add(url=f"https://{dom}/{slug}-{idx}", domain=dom, kind="mirror", article=p.article, source=p.pid, text=replace_numbers(text, alt), age=age, altered=alt)
        for n in [n for n in old]:
            for j in range(int(g.integers(c["stale_copies"][0], c["stale_copies"][1] + 1))):
                age = changes[(p.pid, n)] + int(g.integers(*c["stale_extra_age_days"]))
                sents = sentences(p.text)
                hit = next((i for i, s in enumerate(sents) if n in s), 0)
                k = int(g.integers(c["stale_excerpt_sentences"][0], c["stale_excerpt_sentences"][1] + 1))
                lo = max(0, hit - int(g.integers(0, k)))
                text = " ".join(sents[lo : lo + k])
                alt = {m: v for m, v in stale_map(age).items() if m in text}
                dom = news[int(g.integers(len(news)))]
                add(url=f"https://{dom}/{slug}-{idx}-{j}", domain=dom, kind="stale", article=p.article, source=p.pid, text=replace_numbers(text, alt), age=age, altered=alt)
    arts: dict[str, list[Paragraph]] = {}
    for p in paras:
        arts.setdefault(p.article, []).append(p)
    for art, ps in arts.items():
        for k in range(int(c["spam_per_article"])):
            g = rng(seed, "spam", art, k)
            dom = spam[int(g.integers(len(spam)))]
            url = f"https://{dom}/{k}-{hashlib.blake2b(art.encode(), digest_size=4).hexdigest()}"
            add(url=url, domain=dom, kind="spam", article=art, source=None, text=_spam(art, ps, k, g), age=int(g.integers(0, 400)))
    return World(docs, {p.pid: p for p in paras}, by_source, changes, sloppy)
