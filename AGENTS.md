# AGENTS.md

Ranking for AI-agent web search, measured the way an agent experiences it: does the first page it reads that states an answer state the current one, how fast, and at what cost per query.

## Invariants

1. **Real text, simulated web, provenance truth.** Questions and paragraphs are SQuAD 2.0 at a pinned commit (`config/data.yml`), fetched, never vendored. The web around them (mirrors, stale copies, keyword-stuffed pages, dates, domains) is simulated in `web/world.py` with rates in `config/web.yml`. A page answers a question only if it was copied from the question's paragraph and still states the current value (`web/truth.py`). Nothing else decides labels.
2. **Signals never see labels.** Clusters, domain agreement and page statistics (`index/signals.py`) are computed from the pages alone.
3. **Disjoint training.** The bi-encoder and cross-encoder learn from one set of training questions; the learned ranker from another, on cross-encoder scores it did not train on. Development and held-out questions come from articles no model saw a question about. Held-out runs once (`reports/heldout.lock`).
4. **Every design ranks the same candidates for the same questions**, so differences are paired and come with a bootstrap interval.
5. **The headline metric is grounded@5**, not "answer string in the top 5". String-match labels are audited against provenance in every run, and the gap is reported.
6. **Latency is measured end to end on one CPU thread** (retrieval, features, cross-encoder, ranker, collapse). Cost per query is CPU time times the price in `config/serve.yml`.
7. **Gates are config** (`config/gates.yml`), fixed before held-out; a change after a development run gets an ADR.
8. **Reports are generated** by `rank report`: `REPORT.md`, the README block between `<!-- results:start -->` and `<!-- results:end -->`, `web/public/data/report.json`. Per-question records are in `reports/<split>_queries.jsonl`; `rank why <split> <qid>` prints one.

## Commands

```bash
pip install -e ".[dev]"
rank fetch                # sparse clone of SQuAD 2.0 at the pinned commit
pytest -q
ruff check src tests && ruff format --check src tests && mypy src
rank build                # tokenizer, BM25, signals, bi-encoder, cross-encoder, rankers (models/, not committed)
OMP_NUM_THREADS=1 rank run dev && rank report   # one BLAS thread, so latency is one CPU thread
rank run heldout          # once
cd web && npm ci && npm run dev
```

## Conventions

- Settings in `config/*.yml`. Python 3.12+, ruff line length 200, mypy clean.
- Commits authored by Manoj Kumar Prakash.
