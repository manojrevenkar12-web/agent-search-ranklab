"""SQuAD 2.0 at a pinned commit: articles, paragraphs and answerable questions."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .. import config


@dataclass(frozen=True)
class Paragraph:
    pid: str  # "<split>/<article index>/<paragraph index>"
    article: str
    text: str


@dataclass(frozen=True)
class Question:
    qid: str
    pid: str
    article: str
    text: str
    answers: tuple[str, ...]  # every answer string SQuAD's annotators gave


def _dir() -> Path:
    return config.ROOT / str(config.load("data")["source"]["dir"])


def fetch() -> Path:
    """Sparse clone of the dataset folder at the pinned commit. Only git, no scripts from the repository run."""
    src = config.load("data")["source"]
    d = _dir()
    if all((d / f).exists() for f in src["files"].values()):
        return d
    d.parent.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(a, check=True, capture_output=True)  # noqa: E731
    if not (d / ".git").exists():
        run("git", "clone", "-q", "--filter=blob:none", "--sparse", "--no-checkout", str(src["repo"]), str(d))
    run("git", "-C", str(d), "sparse-checkout", "set", "dataset")
    run("git", "-C", str(d), "checkout", "-q", str(src["commit"]))
    return d


@cache
def load() -> tuple[list[Paragraph], list[Question]]:
    """All paragraphs, and every answerable question, in file order."""
    src = config.load("data")["source"]
    root = fetch()
    paras: list[Paragraph] = []
    qs: list[Question] = []
    for split, rel in src["files"].items():
        data = json.loads((root / rel).read_text(encoding="utf-8"))["data"]
        for ai, art in enumerate(data):
            title = str(art["title"]).replace("_", " ")
            for pi, p in enumerate(art["paragraphs"]):
                pid = f"{split}/{ai}/{pi}"
                paras.append(Paragraph(pid, f"{split}/{title}", p["context"]))
                for q in p["qas"]:
                    if q.get("is_impossible"):
                        continue
                    answers = tuple(dict.fromkeys(a["text"].strip() for a in q["answers"] if a["text"].strip()))
                    if answers:
                        qs.append(Question(q["id"], pid, f"{split}/{title}", q["question"].strip(), answers))
    return paras, qs
