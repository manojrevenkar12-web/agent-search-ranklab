# 4. Three tiers, priced by measured CPU time

## Context
An agent-search API sells depth against latency: a fast lookup for a voice agent, a deeper pass for research. The cross-encoder is the expensive step.

## Decision
- flash: hybrid retrieval and the learned ranker without the cross-encoder.
- fast: the cross-encoder in int8 (ONNX Runtime, dynamic quantisation) on the top 10.
- standard: the cross-encoder in fp32 on the top 30. This is the shipped ranker the gates judge.
All three collapse near-duplicates. Latency is measured end to end on one CPU thread over 300 questions; cost per 1,000 queries is that CPU time at an assumed $0.04 per vCPU-hour.

## Latency budgets
The p95 budgets in `config/gates.yml` (flash 20 ms, fast 60 ms, standard 150 ms) were set after the development run measured 6, 31 and 101 ms on this machine, with headroom for noise. They hold only on comparable hardware.

## Consequences
No GPU was measured. On a GPU the cross-encoder's share of the latency would shrink and the tiers would move closer together; the method (quality per tier against p95 and cost) carries over, the numbers do not.
