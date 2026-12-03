# 3. Signals come from pages, never from labels

## Context
A ranking signal computed with knowledge of the labels would look strong offline and do nothing in production.

## Decision
Page signals are computed from the corpus alone: near-duplicate clusters (MinHash), each page's age and its age rank within its cluster, two domain priors (agreement with the majority of copies, agreement with the newest copy), and keyword-stuffing statistics. Query signals come from the question text alone.

## Finding
The majority-vote domain prior ranks the encyclopedia below the scrapers that copy it: when a fact changes, the old copies outnumber the new one, so the encyclopedia is usually the dissenter. Agreement with the newest copy of the same text does the opposite. Both are kept as features; the ranker learns which to trust, and the ablation table shows what the source group is worth.
