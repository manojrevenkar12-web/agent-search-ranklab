import json

import numpy as np
import pytest

from ranklab import config
from ranklab.evals.metrics import outcome, paired_bootstrap
from ranklab.index.bm25 import BM25
from ranklab.index.signals import compute, minhash_clusters
from ranklab.rank import ltr
from ranklab.rank.features import NAMES, matrix

BASE = "The bridge opened in 1932 and carried 4,000 cars a day across the river near the old harbour wall."


def test_bm25_ranks_the_matching_page_first() -> None:
    bm = BM25.build(["cats sit on mats", "the bridge opened over the river", "dogs chase cats in parks"], 1.2, 0.75)
    idx, _ = bm.top("when did the bridge open over the river", 3)
    assert idx[0] == 1


def test_copies_and_excerpts_cluster_together() -> None:
    texts = [BASE + " It was rebuilt later after a long storm damaged its southern span.", BASE, "Completely different text about apples, pears and the price of fruit in markets today."]
    cl = minhash_clusters(texts)
    assert cl[0] == cl[1] != cl[2]


def test_the_page_that_disagrees_with_the_newest_copy_is_flagged() -> None:
    texts = [BASE, BASE, BASE.replace("1932", "1921")]
    sig = compute(texts, ["a.example", "b.example", "c.example"], [1, 50, 900])
    assert sig.deviates.tolist() == [0, 0, 1]
    assert sig.domain_agrees_newest[2] < sig.domain_agrees_newest[1]


def test_grounded_takes_the_first_page_that_states_a_value() -> None:
    clusters, spam, ideal = np.arange(6), np.zeros(6, dtype=bool), np.array([3, 1, 1])
    stale_first = outcome(np.array([1, 0, 3, 0, 0, 0]), np.array([False, True, False, False, False, False]), clusters, spam, ideal)
    assert not stale_first.grounded and stale_first.current and stale_first.conflict
    ok = outcome(np.array([0, 3, 1, 0, 0, 0]), np.array([False, False, True, False, False, False]), clusters, spam, ideal)
    assert ok.grounded and ok.first_state == 1


def test_duplicate_share_counts_repeated_clusters() -> None:
    o = outcome(np.zeros(10, dtype=int), np.zeros(10, dtype=bool), np.array([1, 1, 1, 2, 3, 4, 5, 6, 7, 8]), np.zeros(10, dtype=bool), np.array([3]))
    assert o.dup_share == pytest.approx(0.2)


def test_collapse_keeps_one_copy_per_cluster_up_front() -> None:
    order = np.array([0, 1, 2, 3])
    assert ltr.collapse(order, np.array([7, 7, 8, 9])).tolist() == [0, 2, 3, 1]


def test_paired_bootstrap_brackets_the_mean() -> None:
    a = np.zeros(400)
    b = np.r_[np.ones(100), np.zeros(300)]
    m, lo, hi = paired_bootstrap(a, b, seed=1)
    assert lo < m < hi and m == pytest.approx(0.25)


def test_feature_matrix_marks_missing_cross_encoder_scores() -> None:
    texts = [BASE, BASE + " More.", "Other page about fruit."]
    sig = compute(texts, ["a", "b", "c"], [1, 2, 3])
    raw = {k: np.array([3.0, 2.0, 1.0], dtype=np.float32) for k in ("bm25", "dense", "rrf", "bm25_rank", "dense_rank")}
    x = matrix("When did the bridge open?", np.arange(3), raw, sig, np.array([1, 2, 3]), None)
    assert x.shape == (3, len(NAMES)) and np.isnan(x[:, NAMES.index("cross")]).all()
    assert x[0, NAMES.index("q_wants_number")] == 1


def test_heldout_refuses_to_run_twice(tmp_path, monkeypatch) -> None:
    from ranklab.lab import study

    monkeypatch.setattr(config, "REPORTS", tmp_path)
    (tmp_path / study.LOCK).write_text(json.dumps({"ran": "2026-12-03"}))
    with pytest.raises(study.HeldOutLocked):
        study.run("heldout")


def test_report_without_results(tmp_path, monkeypatch) -> None:
    from ranklab.lab import report

    monkeypatch.setattr(config, "REPORTS", tmp_path)
    assert "have not run yet" in report.markdown()
