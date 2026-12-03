"""The study: prepare candidates, train the rankers, compare designs on the same queries, time the tiers,
audit the labels, attribute failures, apply the gates. The held-out split runs once behind reports/heldout.lock."""

from __future__ import annotations

import json
import pickle
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import torch

from .. import config
from ..evals.metrics import Outcome, outcome, paired_bootstrap
from ..index import dense
from ..rank import cross, ltr
from ..rank.features import NAMES, matrix
from ..serve import onnx_ce
from ..web.truth import CURRENT, Query, grade, naive_label, splits, wants_number
from .artifacts import Artifacts, _dir, _log, get, hybrid, info

LOCK = "heldout.lock"
ABLATIONS = ["freshness", "duplicates", "source", "stuffing", "freshness+source"]
BEYOND = ["freshness", "duplicates", "source", "stuffing"]  # every group that is not relevance or the query


class HeldOutLocked(RuntimeError):
    pass


@dataclass
class Prepared:
    qids: list[str]
    ids: list[np.ndarray]  # candidates, hybrid order
    x: list[np.ndarray]  # features with fp32 cross-encoder scores (ONNX Runtime) on the deepest tier's candidates
    ce_int8: list[np.ndarray]  # the same candidates scored by the int8 cross-encoder (evaluation splits only)
    grades: list[np.ndarray]
    conflict: list[np.ndarray]
    ideal: list[np.ndarray]  # grades of every page in the index for the query, for nDCG


def _ideal(q: Query, a: Artifacts) -> np.ndarray:
    """Best possible grades for nDCG: every copy of the question's paragraph, then topical pages."""
    w = a.world
    return np.array([grade(q, w.docs[i])[0] for i in w.by_source.get(q.pid, [])] + [1] * 10, dtype=np.int8)


def depth() -> int:
    return max(int(t["cross_depth"]) for t in config.load("serve")["tiers"].values())


def _ce_scores(a: Artifacts, q: str, ids: np.ndarray, depth: int, runtime: str = "torch", threads: int | None = None) -> np.ndarray:
    out = np.full(len(ids), np.nan, dtype=np.float32)
    if depth <= 0:
        return out
    docs = [a.world.docs[int(i)].text for i in ids[:depth]]
    max_len = int(config.load("models")["cross"]["max_len"])
    if runtime == "torch":
        out[:depth] = cross.score(a.ce, a.tok, q, docs, max_len)
    else:
        out[:depth] = onnx_ce.score(a, q, docs, int8=runtime == "onnx-int8", threads=threads)
    return out


def prepare(split: str) -> Prepared:
    a = get()
    path = _dir() / f"prepared_{split}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    _log(f"prepare {split}")
    qs = splits()[split]
    if split == "train_ltr":
        qs = qs[: int(config.load("models")["ltr"]["queries"])]
    ages = np.array([d.age for d in a.world.docs])
    qlen = int(config.load("models")["dense"]["query_len"])
    qvecs = dense.embed_texts(a.bi, a.tok, [q.text for q in qs], qlen)
    p = Prepared([], [], [], [], [], [], [])
    for qi, (q, qv) in enumerate(zip(qs, qvecs, strict=True)):
        if qi % 500 == 0:
            _log(f"prepare {split}: {qi}/{len(qs)}")
        ids, raw = hybrid(a, q.text, qv)
        threads = int(config.load("models")["threads"])  # batch scoring; latency is timed separately on one thread
        ce = _ce_scores(a, q.text, ids, depth(), "onnx-fp32", threads)
        if split != "train_ltr":
            p.ce_int8.append(_ce_scores(a, q.text, ids, depth(), "onnx-int8", threads))
        gc = [grade(q, a.world.docs[int(i)]) for i in ids]
        p.qids.append(q.qid)
        p.ids.append(ids)
        p.x.append(matrix(q.text, ids, raw, a.signals, ages, ce))
        p.grades.append(np.array([g for g, _ in gc], dtype=np.int8))
        p.conflict.append(np.array([c for _, c in gc], dtype=bool))
        p.ideal.append(_ideal(q, a))
    path.write_bytes(pickle.dumps(p))
    return p


def rankers() -> dict[str, lgb.Booster]:
    d = _dir()
    cfg = config.load("models")["ltr"]
    names = {"flash": ([], False), "full": ([], True), "relevance": (BEYOND, True), **{f"full-no-{g}": (g.split("+"), True) for g in ABLATIONS}}
    out: dict[str, lgb.Booster] = {}
    tr: Prepared | None = None
    for name, (drop, use_cross) in names.items():
        path = d / f"ltr_{name}.txt"
        if not path.exists():
            if tr is None:
                tr = prepare("train_ltr")
            _log(f"ranker {name}")
            x = np.concatenate(tr.x)
            y = np.concatenate([ltr.gain(g, c) for g, c in zip(tr.grades, tr.conflict, strict=True)])
            b = ltr.train(cfg, x, y, [len(i) for i in tr.ids], int(config.load("web")["seed"]), drop=drop, use_cross=use_cross)
            b.save_model(str(path))
        out[name] = lgb.Booster(model_file=str(path))
    return out


# ---- designs: every one ranks the same candidates for the same queries ----


def _order_by(score: np.ndarray) -> np.ndarray:
    s = np.where(np.isfinite(score), score, -np.inf)
    return np.argsort(-s, kind="stable")


def ship(rk: lgb.Booster, x: np.ndarray, clusters: np.ndarray, collapse: bool = True) -> np.ndarray:
    o = _order_by(ltr.predict(rk, x))
    return ltr.collapse(o, clusters) if collapse else o


def designs(a: Artifacts, p: Prepared, rk: dict[str, lgb.Booster]) -> dict[str, list[np.ndarray]]:
    """Ranked positions (indices into each query's candidates) for every design, on the same candidates."""
    ci = NAMES.index("cross")
    names = ["hybrid", "cross-encoder", "production", "ranker-flash", "ranker", *[f"standard-no-{g}" for g in ABLATIONS], "flash"]
    out: dict[str, list[np.ndarray]] = {k: [] for k in names}
    for x, ids in zip(p.x, p.ids, strict=True):
        n = len(ids)
        cl = a.signals.cluster[ids]
        out["hybrid"].append(np.arange(n))
        top = np.arange(min(depth(), n))
        out["cross-encoder"].append(np.concatenate([top[_order_by(x[top, ci])], np.arange(len(top), n)]))
        out["production"].append(ship(rk["relevance"], x, cl, collapse=False))
        out["ranker-flash"].append(ship(rk["flash"], x, cl, collapse=False))
        out["ranker"].append(ship(rk["full"], x, cl, collapse=False))
        for g in ABLATIONS:
            out[f"standard-no-{g}"].append(ship(rk[f"full-no-{g}"], x, cl, collapse="duplicates" not in g))
        out["flash"].append(ship(rk["flash"], x, cl))
    return out


def tier_orders(a: Artifacts, p: Prepared, rk: dict[str, lgb.Booster], xs: list[np.ndarray]) -> list[np.ndarray]:
    return [ship(rk["full"], x, a.signals.cluster[ids]) for x, ids in zip(xs, p.ids, strict=True)]


def outcomes(a: Artifacts, p: Prepared, order: list[np.ndarray]) -> list[Outcome]:
    res = []
    for qi, ids in enumerate(p.ids):
        o = order[qi]
        ranked = ids[o]
        res.append(outcome(p.grades[qi][o], p.conflict[qi][o], a.signals.cluster[ranked], np.array([a.world.docs[int(i)].kind == "spam" for i in ranked]), p.ideal[qi]))
    return res


def _bm25_outcomes(a: Artifacts, qs: list[Query], p: Prepared) -> list[Outcome]:
    """Plain BM25 over the whole index (not only the hybrid candidates): the status quo of keyword search."""
    res = []
    for q, ideal in zip(qs, p.ideal, strict=True):
        ids, _ = a.bm25.top(q.text, 100)
        gc = [grade(q, a.world.docs[int(i)]) for i in ids]
        g = np.array([x for x, _ in gc], dtype=np.int8)
        c = np.array([y for _, y in gc], dtype=bool)
        res.append(outcome(g, c, a.signals.cluster[ids], np.array([a.world.docs[int(i)].kind == "spam" for i in ids]), ideal))
    return res


def summary(os_: list[Outcome]) -> dict[str, float]:
    keys = ["grounded", "current", "conflict", "ndcg", "rr", "dup_share", "spam_share"]
    return {k: float(np.mean([getattr(o, k) for o in os_])) for k in keys}


def slices(qs: list[Query]) -> dict[str, np.ndarray]:
    ch = np.array([q.changed for q in qs])
    nu = np.array([q.numeric for q in qs])
    wn = np.array([wants_number(q.text) for q in qs])
    return {"all": np.ones(len(qs), dtype=bool), "fact changed (stale copies exist)": ch, "number, unchanged": nu & ~ch, "no number in the answer": ~nu, "question asks for a number": wn}


# ---- label audit ----


def label_audit(a: Artifacts, qs: list[Query], p: Prepared, orders: dict[str, list[np.ndarray]]) -> dict[str, Any]:
    """String-match labels against provenance truth, on every candidate the rankers saw."""
    kinds: dict[str, int] = {}
    naive_pos = true_pos = both = 0
    conflicts_hidden = 0
    for q, ids, g, c in zip(qs, p.ids, p.grades, p.conflict, strict=True):
        for i, gi, ci in zip(ids, g, c, strict=True):
            d = a.world.docs[int(i)]
            nv = naive_label(q, d)
            naive_pos += nv
            true_pos += gi == CURRENT
            both += nv and gi == CURRENT
            conflicts_hidden += bool(ci)
            if nv and gi != CURRENT:
                k = "keyword-stuffed page" if d.kind == "spam" else ("another paragraph of the same article" if d.article == q.article else "a page about another topic")
                kinds[k] = kinds.get(k, 0) + 1
    naive_hit = {}
    for name in ("hybrid", "production", "standard"):
        hits = []
        for q, ids, o in zip(qs, p.ids, orders[name], strict=True):
            hits.append(any(naive_label(q, a.world.docs[int(i)]) for i in ids[o][:5]))
        naive_hit[name] = float(np.mean(hits))
    return {
        "candidates": int(sum(len(i) for i in p.ids)), "naive_positive": naive_pos, "true_current": true_pos, "agree": both,
        "naive_precision": both / max(1, naive_pos), "naive_recall": both / max(1, true_pos), "false_positive_kinds": kinds,
        "stale_or_corrupted_invisible_to_naive": conflicts_hidden, "naive_hit_at_5": naive_hit,
    }  # fmt: skip


# ---- failure attribution ----


def attribute(a: Artifacts, p: Prepared, order: list[np.ndarray]) -> list[str]:
    causes = []
    for qi, ids in enumerate(p.ids):
        o = order[qi]
        g, c = p.grades[qi][o], p.conflict[qi][o]
        states = (g == 3) | c
        first = int(np.argmax(states[:5])) if states[:5].any() else -1
        if first >= 0 and g[first] == 3:
            causes.append("ok")
        elif first >= 0:
            causes.append("stale or corrupted copy ranked first")
        elif not (g == 3).any():
            causes.append("no current page retrieved")
        else:
            top = [a.world.docs[int(i)] for i in ids[o][:5]]
            cl = a.signals.cluster[ids[o][:5]]
            if sum(d.kind == "spam" for d in top) >= 2:
                causes.append("keyword-stuffed pages above it")
            elif len(set(cl.tolist())) <= 3:
                causes.append("duplicates above it")
            else:
                causes.append("other pages of the topic above it")
    return causes


# ---- tiers: timed end to end ----


def serve_query(a: Artifacts, rk: dict[str, lgb.Booster], q: str, tier: dict[str, Any], ages: np.ndarray) -> np.ndarray:
    qv = dense.embed_texts(a.bi, a.tok, [q], int(config.load("models")["dense"]["query_len"]))[0]
    ids, raw = hybrid(a, q, qv)
    ce = _ce_scores(a, q, ids, int(tier["cross_depth"]), str(tier["runtime"])) if int(tier["cross_depth"]) else None
    x = matrix(q, ids, raw, a.signals, ages, ce)
    s = ltr.predict(rk[str(tier["ranker"])], x)
    return ids[ltr.collapse(_order_by(s), a.signals.cluster[ids])][:10]


def time_tiers(a: Artifacts, rk: dict[str, lgb.Booster], qs: list[Query]) -> dict[str, Any]:
    s = config.load("serve")
    torch.set_num_threads(int(s["threads"]))
    ages = np.array([d.age for d in a.world.docs])
    sample = qs[: int(s["latency_queries"])]
    out: dict[str, Any] = {}
    for name, tier in s["tiers"].items():
        for q in sample[:10]:
            serve_query(a, rk, q.text, tier, ages)
        ms = []
        for q in sample:
            t0 = time.perf_counter()
            serve_query(a, rk, q.text, tier, ages)
            ms.append(1000 * (time.perf_counter() - t0))
        usd = float(np.mean(ms)) / 1000 * 1000 * float(s["cost"]["vcpu_hour_usd"]) / 3600  # CPU-seconds for 1,000 queries x price
        out[name] = {"p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "mean_ms": float(np.mean(ms)), "usd_per_1k": usd, **tier}
    torch.set_num_threads(int(config.load("models")["threads"]))
    return out


def tier_x(p: Prepared, d: int, int8: bool) -> list[np.ndarray]:
    """Features with the cross-encoder scores a tier computes: its depth, fp32 or int8."""
    ci, gi = NAMES.index("cross"), NAMES.index("cross_gap")
    xs = []
    for qi, x in enumerate(p.x):
        ce = (p.ce_int8[qi] if int8 else x[:, ci]).copy()
        ce[d:] = np.nan
        x2 = x.copy()
        x2[:, ci] = ce
        x2[:, gi] = (np.nanmax(ce) - ce) if np.isfinite(ce).any() else ce
        xs.append(x2)
    return xs


# ---- the run ----


def machine() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), cpu)
    except OSError:
        pass
    return {"cpu": cpu, "torch": torch.__version__, "lightgbm": lgb.__version__, "python": platform.python_version()}


def run_split(split: str) -> dict[str, Any]:
    a = get()
    rk = rankers()
    qs = splits()[split]
    p = prepare(split)
    seed = int(config.load("seeds")["bootstrap"])
    tiers = config.load("serve")["tiers"]
    orders = designs(a, p, rk)
    for name, t in tiers.items():
        if int(t["cross_depth"]):
            orders[name] = tier_orders(a, p, rk, tier_x(p, int(t["cross_depth"]), str(t["runtime"]) == "onnx-int8"))
    orders["standard-int8"] = tier_orders(a, p, rk, tier_x(p, int(tiers["standard"]["cross_depth"]), True))
    res: dict[str, list[Outcome]] = {k: outcomes(a, p, v) for k, v in orders.items() if k != "bm25"}
    res["bm25"] = _bm25_outcomes(a, qs, p)
    sl = slices(qs)
    table = {name: {s: summary([o for o, m in zip(os_, mask, strict=True) if m]) for s, mask in sl.items()} for name, os_ in res.items()}
    grounded = {k: np.array([o.grounded for o in v]) for k, v in res.items()}
    base = config.load("gates")["baseline"]
    ci = {k: paired_bootstrap(grounded[base], grounded[k], seed) for k in grounded if k != base}
    ci_bm25 = {k: paired_bootstrap(grounded["bm25"], grounded[k], seed) for k in ("cross-encoder", "production", "standard")}
    _log(f"{split}: latency")
    lat = time_tiers(a, rk, qs)
    causes = {k: attribute(a, p, orders[k]) for k in ("production", "standard")}
    cause_counts = {k: {c: v.count(c) for c in sorted(set(v)) if c != "ok"} for k, v in causes.items()}
    per_query = []
    for i, q in enumerate(qs):
        per_query.append({
            "qid": q.qid, "question": q.text, "changed": q.changed, "numeric": q.numeric,
            **{f"grounded_{k}": bool(res[k][i].grounded) for k in ("bm25", "production", "flash", "fast", "standard")},
            "cause_production": causes["production"][i], "cause_standard": causes["standard"][i],
        })  # fmt: skip
    examples: list[dict[str, Any]] = []
    # the questions the console shows: where production fails and the shipped ranker does not, by cause, a few of each
    picks: list[int] = []
    for cause in ("stale or corrupted copy ranked first", "duplicates above it", "keyword-stuffed pages above it"):
        picks += [i for i in range(len(qs)) if causes["production"][i] == cause and res["standard"][i].grounded][:3]
    for i in picks:
        q = qs[i]
        lists = {k: [_page(a, q, int(d)) for d in p.ids[i][orders[k][i]][:5]] for k in ("production", "standard")}
        examples.append({"qid": q.qid, "question": q.text, "answers": list(q.answers), "cause": causes["production"][i], "lists": lists})
    return {
        "split": split, "machine": machine(), "artifacts": info(), "queries": len(qs), "candidates_per_query": int(config.load("models")["candidates"]["keep"]),
        "index_pages": len(a.world.docs), "page_kinds": _kinds(a), "slices": {k: int(v.sum()) for k, v in sl.items()},
        "table": table, "ci_vs_production": {k: list(v) for k, v in ci.items()}, "ci_vs_bm25": {k: list(v) for k, v in ci_bm25.items()},
        "latency": lat, "label_audit": label_audit(a, qs, p, orders), "causes": cause_counts, "examples": examples,
        "importance": _importance(rk["full"]), "per_query": per_query,
    }  # fmt: skip


def _page(a: Artifacts, q: Query, did: int) -> dict[str, Any]:
    d = a.world.docs[did]
    g, c = grade(q, d)
    label = "current answer" if g == CURRENT else ("stale or corrupted value" if c else ("keyword-stuffed" if d.kind == "spam" else "no answer"))
    return {"url": d.url, "age_days": d.age, "label": label, "kind": d.kind, "cluster": int(a.signals.cluster[did]), "snippet": d.text[:220]}


def _kinds(a: Artifacts) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in a.world.docs:
        out[d.kind] = out.get(d.kind, 0) + 1
    return out


def _importance(b: lgb.Booster) -> list[dict[str, Any]]:
    gain = b.feature_importance("gain")
    tot = float(gain.sum()) or 1.0
    return sorted(({"feature": n, "share": float(g) / tot} for n, g in zip(b.feature_name(), gain, strict=True)), key=lambda r: -r["share"])


def gates(res: dict[str, Any]) -> dict[str, Any]:
    g = config.load("gates")
    t = res["table"]
    ship, base = g["shipped"], g["baseline"]
    rows = []
    lo = res["ci_vs_production"][ship][1]
    floor = float(g["min_grounded_gain"])
    rows.append({"gate": f"grounded@5 gain of {ship} over {base}, lower end of 95% interval", "value": lo, "limit": f"> {100 * floor:.0f} pts", "pass": lo > floor})
    for s in t[ship]:
        if s == "all":
            continue
        ch = t[ship][s]["grounded"] - t[base][s]["grounded"]
        rows.append({"gate": f"slice '{s}': grounded@5 change against {base}", "value": ch, "limit": f"≥ −{100 * float(g['max_slice_drop']):.0f} pt", "pass": ch >= -float(g["max_slice_drop"])})
    d8 = t["standard"]["all"]["grounded"] - t["standard-int8"]["all"]["grounded"]
    rows.append({"gate": "int8 cross-encoder: grounded@5 loss against fp32", "value": d8, "limit": f"≤ {100 * float(g['int8_max_drop']):.1f} pts", "pass": d8 <= float(g["int8_max_drop"])})
    for tier, budget in g["latency_p95_ms"].items():
        if budget is None:
            continue
        v = res["latency"][tier]["p95_ms"]
        rows.append({"gate": f"{tier}: p95 latency, one CPU thread", "value": v, "limit": f"≤ {budget} ms", "pass": v <= float(budget)})
    return {"rows": rows, "pass": all(r["pass"] for r in rows)}


def _plain(o: object) -> object:
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def write(split: str, res: dict[str, Any]) -> None:
    config.REPORTS.mkdir(exist_ok=True)
    pq = res.pop("per_query")
    (config.REPORTS / f"{split}.json").write_text(json.dumps(res, indent=1, default=_plain) + "\n", encoding="utf-8")
    with open(config.REPORTS / f"{split}_queries.jsonl", "w", encoding="utf-8") as f:
        for row in pq:
            f.write(json.dumps(row, default=_plain) + "\n")


def run(split: str) -> dict[str, Any]:
    if split == "heldout":
        lock = config.REPORTS / LOCK
        if lock.exists():
            raise HeldOutLocked(f"the held-out topics already ran ({lock.read_text(encoding='utf-8').strip()})")
    res = run_split(split)
    res["gates"] = gates(res)
    write(split, res)
    if split == "heldout":
        (config.REPORTS / LOCK).write_text(json.dumps({"ran": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n", encoding="utf-8")
    return res
