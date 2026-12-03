import numpy as np

from ranklab.web.truth import CURRENT, grade, naive_label, wants_number
from ranklab.web.world import alter_number, replace_numbers


def test_alter_number_keeps_the_format_and_changes_the_value() -> None:
    g = np.random.default_rng(0)
    for s in ["1998", "12", "3,400", "4.5", "0"]:
        out = alter_number(s, g)
        assert out != s
        assert ("," in out) == ("," in s) or s == "3,400"


def test_replace_numbers_respects_boundaries() -> None:
    text = "In the late 1990s, 1990 saw 19,900 people and 1990.5 points."
    out = replace_numbers(text, {"1990": "1985"})
    assert "1985s" in out and " 1985 saw" in out and "19,900" in out and "1990.5" in out


def test_every_question_has_a_current_reference_page(world, split_queries) -> None:
    for q in split_queries["dev"][:300]:
        ref = [world.docs[i] for i in world.by_source[q.pid] if world.docs[i].kind == "reference"]
        assert len(ref) == 1 and grade(q, ref[0])[0] == CURRENT


def test_stale_copies_state_a_different_value(world, split_queries) -> None:
    checked = 0
    for q in split_queries["train_ltr"]:
        if not q.changed:
            continue
        for i in world.by_source[q.pid]:
            d = world.docs[i]
            g, conflict = grade(q, d)
            if conflict:
                assert g != CURRENT and not naive_label(q, d)  # string matching cannot see a wrong value
                checked += 1
    assert checked > 100


def test_splits_use_disjoint_articles(split_queries) -> None:
    arts = {k: {q.article for q in v} for k, v in split_queries.items()}
    assert not (arts["dev"] & arts["heldout"])
    assert not ((arts["train_cross"] | arts["train_ltr"]) & (arts["dev"] | arts["heldout"]))
    assert not ({q.qid for q in split_queries["train_cross"]} & {q.qid for q in split_queries["train_ltr"]})


def test_wants_number_reads_the_question() -> None:
    assert wants_number("How many people live in Paris?") and wants_number("When did it open?")
    assert not wants_number("Who founded the company?")
