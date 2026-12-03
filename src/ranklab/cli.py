"""rank fetch | build | run dev|heldout | report | gate <split> | why <split> <qid>"""

from __future__ import annotations

import argparse
import json
import sys

from . import config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rank")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="sparse-clone SQuAD 2.0 at the pinned commit")
    sub.add_parser("build", help="tokenizer, BM25, page signals, bi-encoder, cross-encoder, rankers")
    r = sub.add_parser("run", help="run a split; held-out runs once")
    r.add_argument("split", choices=["dev", "heldout"])
    sub.add_parser("report", help="REPORT.md, the README block and the console data from reports/*.json")
    g = sub.add_parser("gate", help="print the gates of a committed run; exit 1 if one fails")
    g.add_argument("split", choices=["dev", "heldout"])
    w = sub.add_parser("why", help="the per-query record behind every number")
    w.add_argument("split", choices=["dev", "heldout"])
    w.add_argument("qid")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        from .data.squad import fetch

        print(fetch())
    elif a.cmd == "build":
        from .lab import study
        from .lab.artifacts import get

        get()
        study.rankers()
    elif a.cmd == "run":
        from .lab import study

        res = study.run(a.split)
        print(f"{a.split}: gates {'pass' if res['gates']['pass'] else 'FAIL'}")
    elif a.cmd == "report":
        from .lab.report import write_all

        for p in write_all():
            print(f"wrote {p.relative_to(config.ROOT)}")
    elif a.cmd == "gate":
        res = json.loads((config.REPORTS / f"{a.split}.json").read_text(encoding="utf-8"))
        for row in res["gates"]["rows"]:
            print(f"{'pass' if row['pass'] else 'FAIL'}  {row['gate']}  {row['value']:.4f}  {row['limit']}")
        return 0 if res["gates"]["pass"] else 1
    elif a.cmd == "why":
        with open(config.REPORTS / f"{a.split}_queries.jsonl", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["qid"] == a.qid:
                    print(json.dumps(row, indent=1))
                    return 0
        print(f"no question {a.qid} in {a.split}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
