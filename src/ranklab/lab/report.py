"""reports/*.json -> REPORT.md, the README results block and the console data. Never hand-edited."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import config

START, END = "<!-- results:start -->", "<!-- results:end -->"
DESIGNS = [
    ("bm25", "BM25 over the whole index (keyword search)"),
    ("hybrid", "Hybrid retrieval: BM25 + bi-encoder, weighted reciprocal-rank fusion"),
    ("cross-encoder", "Hybrid + cross-encoder rerank of the top 30"),
    ("production", "Production: learned ranker on relevance features only"),
    ("ranker-flash", "Learned ranker with the new signals, no cross-encoder"),
    ("ranker", "Learned ranker with the new signals and the cross-encoder"),
    ("flash", "Tier flash: + near-duplicates collapsed, no cross-encoder"),
    ("fast", "Tier fast: + cross-encoder (int8) on the top 10"),
    ("standard", "Tier standard: + cross-encoder on the top 30 (shipped)"),
]


def _load(split: str) -> dict[str, Any] | None:
    p = config.REPORTS / f"{split}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def pts(x: float) -> str:
    return f"{100 * x:+.1f} pts"


def headline(r: dict[str, Any]) -> list[str]:
    t = r["table"]
    b, p, s = t["bm25"]["all"], t["production"]["all"], t["standard"]["all"]
    m, lo, hi = r["ci_vs_production"]["standard"]
    ch = "fact changed (stale copies exist)"
    lat = r["latency"]
    return [
        f"- **Grounded answer@5** (the first page in the top 5 that states a value states the current one): BM25 {pct(b['grounded'])}, "
        f"production {pct(p['grounded'])}, shipped ranker **{pct(s['grounded'])}** ({pts(m)} over production, 95% CI {pts(lo)} to {pts(hi)}), on {r['queries']:,} questions.",
        f"- Where a fact changed and stale copies exist: production {pct(t['production'][ch]['grounded'])}, shipped **{pct(t['standard'][ch]['grounded'])}** ({r['slices'][ch]} questions).",
        f"- Top-10 slots spent on near-duplicates: production {pct(p['dup_share'])}, shipped {pct(s['dup_share'])}; on keyword-stuffed pages: {pct(p['spam_share'])} and {pct(s['spam_share'])}.",
        f"- Latency on one CPU thread, p95: flash **{lat['flash']['p95_ms']:.0f} ms**, fast {lat['fast']['p95_ms']:.0f} ms, standard {lat['standard']['p95_ms']:.0f} ms; "
        f"cost per 1,000 queries ${lat['flash']['usd_per_1k']:.4f} to ${lat['standard']['usd_per_1k']:.4f} of CPU time.",
    ]


def gate_table(r: dict[str, Any]) -> list[str]:
    out = ["| Gate | Value | Limit | |", "|---|---:|---|---|"]
    for g in r["gates"]["rows"]:
        v = g["value"]
        val = f"{v:.0f} ms" if "latency" in g["gate"] else pts(v)
        out.append(f"| {g['gate']} | {val} | {g['limit']} | {'pass' if g['pass'] else '**fail**'} |")
    return out


def design_table(r: dict[str, Any]) -> list[str]:
    out = ["| Design | Grounded@5 | Current page in top 5 | Stale copy in top 5 | nDCG@10 | MRR | Duplicate slots @10 | Stuffed slots @10 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in DESIGNS:
        a = r["table"][k]["all"]
        out.append(f"| {label} | {pct(a['grounded'])} | {pct(a['current'])} | {pct(a['conflict'])} | {a['ndcg']:.3f} | {a['rr']:.3f} | {pct(a['dup_share'])} | {pct(a['spam_share'])} |")
    return out


def slice_table(r: dict[str, Any]) -> list[str]:
    cols = [("bm25", "BM25"), ("production", "Production"), ("flash", "Flash"), ("fast", "Fast"), ("standard", "Standard")]
    out = ["| Slice | Questions | " + " | ".join(c for _, c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for s, n in r["slices"].items():
        out.append(f"| {s} | {n:,} | " + " | ".join(pct(r["table"][k][s]["grounded"]) for k, _ in cols) + " |")
    return out


def ablation_table(r: dict[str, Any]) -> list[str]:
    t = r["table"]
    full = t["standard"]["all"]["grounded"]
    out = ["| Shipped ranker without | Grounded@5 | Change | Stale copy in top 5 | Duplicate slots @10 |", "|---|---:|---:|---:|---:|"]
    for g in ("freshness", "duplicates", "source", "stuffing", "freshness+source"):
        a = t[f"standard-no-{g}"]["all"]
        out.append(f"| {g.replace('+', ' and ')} signals | {pct(a['grounded'])} | {pts(a['grounded'] - full)} | {pct(a['conflict'])} | {pct(a['dup_share'])} |")
    return out


def tier_table(r: dict[str, Any]) -> list[str]:
    out = ["| Tier | Cross-encoder | Grounded@5 | p50 | p95 | CPU cost per 1,000 queries |", "|---|---|---:|---:|---:|---:|"]
    for k, v in r["latency"].items():
        ce = "none" if not v["cross_depth"] else f"top {v['cross_depth']}, {v['runtime']}"
        out.append(f"| {k} | {ce} | {pct(r['table'][k]['all']['grounded'])} | {v['p50_ms']:.0f} ms | {v['p95_ms']:.0f} ms | ${v['usd_per_1k']:.4f} |")
    i8 = r["table"]["standard-int8"]["all"]["grounded"]
    out += ["", f"Standard with the int8 cross-encoder: grounded@5 {pct(i8)} against {pct(r['table']['standard']['all']['grounded'])} in fp32."]
    return out


def audit_lines(r: dict[str, Any]) -> list[str]:
    la = r["label_audit"]
    kinds = ", ".join(f"{k} {v:,}" for k, v in sorted(la["false_positive_kinds"].items(), key=lambda kv: -kv[1]))
    nh = la["naive_hit_at_5"]
    t = r["table"]
    return [
        f"- Of {la['candidates']:,} candidate pages, string matching calls {la['naive_positive']:,} answer-bearing; "
        f"{la['agree']:,} of them are ({pct(la['naive_precision'])} precision). The rest: {kinds}.",
        f"- {la['stale_or_corrupted_invisible_to_naive']:,} candidates state a stale or corrupted value. String matching cannot see them: they look like misses, not wrong answers.",
        f"- 'Answer string in the top 5' would report production at {pct(nh['production'])} and the shipped ranker at {pct(nh['standard'])}; "
        f"grounded@5 is {pct(t['production']['all']['grounded'])} and {pct(t['standard']['all']['grounded'])}.",
    ]


def cause_table(r: dict[str, Any]) -> list[str]:
    c = r["causes"]
    causes = sorted(set(c["production"]) | set(c["standard"]), key=lambda k: -c["production"].get(k, 0))
    out = ["| Why grounded@5 failed | Production | Shipped |", "|---|---:|---:|"]
    for k in causes:
        out.append(f"| {k} | {c['production'].get(k, 0):,} | {c['standard'].get(k, 0):,} |")
    return out


def importance_lines(r: dict[str, Any]) -> list[str]:
    return ["| Feature | Share of split gain |", "|---|---:|", *[f"| `{f['feature']}` | {pct(f['share'])} |" for f in r["importance"][:10]]]


def section(r: dict[str, Any], title: str) -> list[str]:
    m = r["machine"]
    where = f"{r['queries']:,} questions over {r['index_pages']:,} pages ({', '.join(f'{v:,} {k}' for k, v in r['page_kinds'].items())}). {m['cpu']}, torch {m['torch']}, LightGBM {m['lightgbm']}."
    out = [f"### {title}", "", where, "", *headline(r), "", *gate_table(r), ""]
    out += ["#### Designs on the same candidates", "", *design_table(r), ""]
    out += ["#### Grounded@5 by slice", "", *slice_table(r), ""]
    out += ["#### What each signal group is worth", "", *ablation_table(r), ""]
    out += ["#### Tiers: quality against latency and cost", "", *tier_table(r), ""]
    out += ["#### Checking the labels behind the numbers", "", *audit_lines(r), ""]
    out += ["#### Failures, attributed", "", *cause_table(r), ""]
    out += ["#### What the shipped ranker uses", "", *importance_lines(r), ""]
    return out


def markdown() -> str:
    dev, ho = _load("dev"), _load("heldout")
    out = ["## Results (generated by `rank report`)", ""]
    out += section(ho, "Held-out topics, run once") if ho else ["The held-out topics have not run yet.", ""]
    out += section(dev, "Development") if dev else ["Development has not run yet.", ""]
    return "\n".join(out)


def examples(r: dict[str, Any]) -> list[str]:
    out = []
    for ex in r["examples"][:3]:
        out += [f"**{ex['question']}** (answer: {' / '.join(ex['answers'])})", ""]
        for k in ("production", "standard"):
            out.append(f"- {k}: " + "; ".join(f"{p['label']} ({p['age_days']} days old)" for p in ex["lists"][k]))
        out.append("")
    return out


def write_all() -> list[Path]:
    md = markdown()
    full = ["# Agent search ranklab report", "", "Generated by `rank report` from `reports/*.json`. Do not edit by hand.", "", md]
    for split in ("heldout", "dev"):
        r = _load(split)
        if r and r["examples"]:
            full += [f"## Examples where the shipped ranker and production disagree ({split})", "", *examples(r)]
    rep = config.ROOT / "REPORT.md"
    rep.write_text("\n".join(full).rstrip() + "\n", encoding="utf-8")
    readme = config.ROOT / "README.md"
    written = [rep]
    if readme.exists():
        s = readme.read_text(encoding="utf-8")
        if START in s and END in s:
            s = s.split(START)[0] + START + "\n" + md + "\n" + END + s.split(END)[1]
            readme.write_text(s, encoding="utf-8")
            written.append(readme)
    web = config.ROOT / "web" / "public" / "data"
    if web.parent.exists():
        web.mkdir(parents=True, exist_ok=True)
        (web / "report.json").write_text(json.dumps({"dev": _load("dev"), "heldout": _load("heldout")}, indent=1) + "\n", encoding="utf-8")
        written.append(web / "report.json")
    return written
