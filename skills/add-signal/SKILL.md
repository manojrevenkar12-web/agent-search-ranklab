# Add a ranking signal

1. Compute it in `index/signals.py` (page-level) or `rank/features.py` (query-level) from pages and the query only. Never read `web/truth.py` from a signal.
2. Add its name to a group in `rank/features.py::GROUPS`, or a new group, and add the group to `lab/study.py::ABLATIONS` so its worth is measured by removing it.
3. Delete `models/<key>/ltr_*.txt` and `prepared_*.pkl`, then `rank build && rank run dev && rank report`.
4. Read the ablation table and the slices: a signal that helps one slice and hurts another must say so in the README.
5. Do not touch the held-out split.
