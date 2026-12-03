# 1. Grounded@5 is the headline metric

## Context
An agent reading search results takes the first page that states an answer as the answer. Classic metrics (nDCG, "answer string in the top k") reward a list that contains the right page somewhere, even when a stale copy stating an old value sits above it. String matching also cannot see a wrong value: a page that says "1921" where the answer is "1932" looks like a miss, not a wrong answer.

## Decision
The headline is grounded@5: among the top 5, the first page that states a value for the fact asked about must state the current one. nDCG@10, MRR, current-page-in-top-5, stale-copy-in-top-5, duplicate and keyword-stuffed slots are reported beside it.

## Consequences
A ranker that puts the current page at rank 3 and a stale copy at rank 1 scores 0, even though recall@5 calls it a hit. The label audit in every run reports how far string-match metrics would have drifted from this.
