"""Builds and caches everything the rankers need: tokenizer, BM25, page signals, bi-encoder and page
embeddings, cross-encoder. Keyed by a hash of the configs, stored in models/ (not committed)."""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from .. import config
from ..index import dense
from ..index.bm25 import BM25
from ..index.encoder import build as build_encoder
from ..index.signals import Signals, compute
from ..index.text import train_wordpiece
from ..rank import cross
from ..web.truth import grade, splits
from ..web.world import World, build, rng


@dataclass
class Artifacts:
    world: World
    tok: Tokenizer
    bm25: BM25
    signals: Signals
    bi: dense.BiEncoder
    doc_emb: np.ndarray
    ce: cross.CrossEncoder
    key: str


def key() -> str:
    m = config.load("models")
    raw = json.dumps([config.load("data"), config.load("web"), {k: m[k] for k in ("tokenizer", "bm25", "encoder", "dense", "cross", "candidates")}], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _dir() -> Path:
    return config.MODELS / key()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hybrid(a: Artifacts, query: str, qvec: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Reciprocal-rank fusion of BM25 and the bi-encoder; returns the kept candidates and their raw scores."""
    c = config.load("models")["candidates"]
    bs = a.bm25.scores(query)
    if qvec is None:
        qvec = dense.embed_texts(a.bi, a.tok, [query], int(config.load("models")["dense"]["query_len"]))[0]
    ds = a.doc_emb @ qvec
    kb, kd, rk, wd = int(c["bm25"]), int(c["dense"]), float(c["rrf_k"]), float(c["dense_weight"])
    tb = np.argpartition(-bs, kb)[:kb]
    tb = tb[np.argsort(-bs[tb], kind="stable")]
    td = np.argpartition(-ds, kd)[:kd]
    td = td[np.argsort(-ds[td], kind="stable")]
    rrf: dict[int, float] = {}
    rb = {int(d): r for r, d in enumerate(tb)}
    rd = {int(d): r for r, d in enumerate(td)}
    for d in set(rb) | set(rd):
        rrf[d] = (1 / (rk + rb[d] + 1) if d in rb else 0.0) + (wd / (rk + rd[d] + 1) if d in rd else 0.0)
    keep = sorted(rrf, key=lambda d: (-rrf[d], d))[: int(c["keep"])]
    ids = np.array(keep, dtype=np.int64)
    return ids, {
        "bm25": bs[ids], "dense": ds[ids], "rrf": np.array([rrf[d] for d in keep], dtype=np.float32),
        "bm25_rank": np.array([rb.get(d, kb) for d in keep], dtype=np.float32), "dense_rank": np.array([rd.get(d, kd) for d in keep], dtype=np.float32),
    }  # fmt: skip


@cache
def get() -> Artifacts:
    cfg = config.load("models")
    torch.set_num_threads(int(cfg["threads"]))
    d = _dir()
    d.mkdir(parents=True, exist_ok=True)
    w = build()
    sp = splits()
    texts = [doc.text for doc in w.docs]
    seed = int(config.load("web")["seed"])
    if not (d / "tokenizer.json").exists():
        _log("tokenizer")
        train_wordpiece(texts + [q.text for q in sp["train_cross"]], int(cfg["tokenizer"]["vocab"]), int(cfg["tokenizer"]["min_frequency"]), d / "tokenizer.json")
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    if not (d / "bm25.pkl").exists():
        _log("bm25")
        (d / "bm25.pkl").write_bytes(pickle.dumps(BM25.build(texts, float(cfg["bm25"]["k1"]), float(cfg["bm25"]["b"]))))
    bm = pickle.loads((d / "bm25.pkl").read_bytes())
    if not (d / "signals.pkl").exists():
        _log("signals")
        (d / "signals.pkl").write_bytes(pickle.dumps(compute(texts, [doc.domain for doc in w.docs], [doc.age for doc in w.docs])))
    sig = pickle.loads((d / "signals.pkl").read_bytes())
    dc = cfg["dense"]
    bi = dense.BiEncoder(build_encoder(cfg, tok.get_vocab_size(), max(int(dc["query_len"]), int(dc["doc_len"]))))
    if not (d / "dense.pt").exists():
        _log("bi-encoder")
        qs = sp["train_cross"]
        pos, hard = [], []
        for q in qs:
            pos.append(w.paragraphs[q.pid].text)
            top, _ = bm.top(q.text, 10)
            neg = [int(i) for i in top if w.docs[int(i)].source != q.pid]
            hard.append(w.docs[neg[0]].text if neg else w.docs[int(rng(seed, "neg", q.qid).integers(len(w.docs)))].text)
        t0 = time.time()
        model = dense.train(cfg, tok, [q.text for q in qs], pos, hard, seed)
        torch.save(model.state_dict(), d / "dense.pt")
        (d / "dense.json").write_text(json.dumps({"seconds": time.time() - t0, "pairs": len(qs)}))
    bi.load_state_dict(torch.load(d / "dense.pt"))
    bi.eval()
    if not (d / "doc_emb.npy").exists():
        _log("page embeddings")
        np.save(d / "doc_emb.npy", dense.embed_texts(bi, tok, texts, int(dc["doc_len"])))
    emb = np.load(d / "doc_emb.npy")
    cc = cfg["cross"]
    ce = cross.CrossEncoder(build_encoder(cfg, tok.get_vocab_size(), int(cc["max_len"]), pair=True))
    a = Artifacts(w, tok, bm, sig, bi, emb, ce, key())
    if not (d / "cross.pt").exists():
        _log("cross-encoder pairs")
        pairs, ys = [], []
        qv = dense.embed_texts(bi, tok, [q.text for q in sp["train_cross"]], int(dc["query_len"]))
        for q, v in zip(sp["train_cross"], qv, strict=True):
            ids, _ = hybrid(a, q.text, v)
            ids = ids[:30]
            states = [int(i) for i in ids if (lambda gc: gc[0] == 3 or gc[1])(grade(q, w.docs[int(i)]))]
            if not states:
                states = [w.by_source[q.pid][0]]
            others = [int(i) for i in ids if int(i) not in states]
            g = rng(seed, "ce", q.qid)
            pairs.append((q.text, w.docs[states[int(g.integers(len(states)))]].text))
            ys.append(1.0)
            for j in g.permutation(len(others))[: int(cc["negatives"])]:
                pairs.append((q.text, w.docs[others[int(j)]].text))
                ys.append(0.0)
        _log(f"cross-encoder on {len(pairs)} pairs")
        t0 = time.time()
        ce_model = cross.train(cfg, tok, pairs, ys, seed)
        torch.save(ce_model.state_dict(), d / "cross.pt")
        (d / "cross.json").write_text(json.dumps({"seconds": time.time() - t0, "pairs": len(pairs)}))
    ce.load_state_dict(torch.load(d / "cross.pt"))
    ce.eval()
    return a


def info() -> dict[str, Any]:
    d = _dir()
    out: dict[str, Any] = {"key": key()}
    for name in ("dense", "cross"):
        p = d / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out
