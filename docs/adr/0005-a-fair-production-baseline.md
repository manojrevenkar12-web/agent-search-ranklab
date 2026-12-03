# 5. A fair production baseline, and a cross-encoder that learns

## Context
The first development run compared the shipped ranker with "production" defined as hybrid retrieval plus a cross-encoder rerank. Production scored 21.8% grounded@5 against 80.0% for plain BM25, and the shipped ranker gained 66 points. That gain was not a finding: the cross-encoder had not learned. On development candidates its scores separated relevant pages from the rest with an AUC of 0.56 (BM25: 0.91), and its outputs sat near the training prior for every input. Both neural models are trained from scratch because no pretrained encoder was reachable, and a two-layer transformer given 20,000 questions for one epoch learned topic, not relevance. The bi-encoder had the same problem in a milder form, and fusing it with BM25 at equal weight made the hybrid list worse than BM25 alone.

## Decision
On development, before any held-out run:
- The cross-encoder gets segment and exact-match embeddings: each token is flagged if it also occurs in the other segment, as in DrQA. A small model can then learn lexical overlap at once and spend its capacity on the rest. The learning rate fell from 1e-3 to 5e-4. The training loss is logged.
- The bi-encoder's weight in reciprocal-rank fusion is 0.25, chosen on training questions by recall of current pages in the top 30.
- "Production" is now the strongest relevance-only system available: LambdaMART on BM25, bi-encoder and cross-encoder scores, ranks and gaps, with no freshness, duplicate, source or stuffing signal. The gain of the shipped ranker over it is the value of the signals beyond relevance, and nothing else. Hybrid + cross-encoder stays in the table as its own row.
- A combined ablation (freshness and source together) is added, because the first run showed each group could stand in for the other.

## Consequences
The first run's 66-point gain is withdrawn; this record keeps it so nobody quotes it. Every number in the README comes from the run after these changes.
