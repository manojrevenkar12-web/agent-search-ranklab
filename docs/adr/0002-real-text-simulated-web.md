# 2. Real questions and paragraphs, a simulated web around them

## Context
Ranking for agent search has to deal with things public QA datasets do not contain: copies of the same text, copies made before a fact changed, keyword-stuffed pages, page dates and domains. Large public corpora (MS MARCO, BEIR, Wikipedia dumps, Hugging Face) were not reachable from the build environment; GitHub was.

## Decision
Use SQuAD 2.0 (real Wikipedia paragraphs and real crowd-written questions, fetched from GitHub at a pinned commit) for all text, and simulate the web around it with stated rates (`config/web.yml`): mirrors, sloppy mirrors that corrupt numbers, numeric facts that changed at a known date with every older copy stating the old value, news excerpts written before a change, and keyword-stuffed pages built from an article's words. Truth is provenance, so labels are exact.

## Consequences
Relevance numbers are on real text; the size of each signal's gain depends on how much staleness, duplication and stuffing the simulation contains, and the README says so. SQuAD questions share many words with their paragraph, which makes BM25 strong; the interesting work is beyond relevance, which is what the ranking signals target. Both neural models are trained from scratch (no pretrained encoder was reachable), so they are small and weaker than production models.
