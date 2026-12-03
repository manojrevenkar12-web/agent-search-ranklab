# Run the study

1. `pytest -q` and the linters.
2. `rank build` (cached by config hash; delete `models/<key>/` to retrain from scratch).
3. `rank run dev && rank report && rank gate dev`.
4. If a gate fails on development, find the cause first. Changing a gate needs an ADR in `docs/adr`.
5. Held-out: `rank run heldout` once, then commit `reports/heldout.lock` with its results in one commit.
