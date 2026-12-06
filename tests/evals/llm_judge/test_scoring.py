from datetime import datetime, timedelta

import pytest

from evals.core.models import ItemLabel, SampleLabels
from evals.llm_judge.scoring import (
    SCORING_PATH,
    Scoring,
    Weights,
    contribution,
    groups,
    load_scoring,
    redundant,
    scored_winner,
    scores,
)

CUTOFF = datetime.fromisoformat("2026-11-20T12:00:00+00:00")
SCORING = Scoring(
    weights=Weights(player_role=4, own_offense=3, opponent_defense=2, game_context=1, unrelated=-0.5),
    half_life_days=5,
    tie_margin=0.25,
    redundancy_penalty=-0.25,
)


def _label(doc_id, category="player_role", same_as=None, age=0):
    published_at = (CUTOFF - timedelta(days=age)).isoformat()
    return ItemLabel(doc_id=doc_id, published_at=published_at, category=category, same_as_doc_id=same_as, reason="r")


def _labels(a, b, items):
    return SampleLabels(
        gsis_id="x", cutoff=CUTOFF.isoformat(), lists={"a": a, "b": b}, shown_order=[i.doc_id for i in items],
        items=items,
    )


def test_default_scoring_file_loads():
    assert load_scoring(SCORING_PATH) == SCORING


def test_unknown_scoring_key_raises(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(SCORING_PATH.read_text() + "extra: 1\n")

    with pytest.raises(ValueError, match="extra"):
        load_scoring(path)


def test_positive_weights_halve_every_half_life():
    assert contribution("player_role", 0, SCORING) == 4
    assert contribution("own_offense", 5, SCORING) == pytest.approx(1.5)
    assert contribution("game_context", 10, SCORING) == pytest.approx(0.25)


def test_negative_weights_do_not_decay():
    assert contribution("unrelated", 0, SCORING) == contribution("unrelated", 20, SCORING) == -0.5


def test_same_as_links_group_transitively():
    items = [_label("1"), _label("2", same_as="1"), _label("3", same_as="2"), _label("4")]

    group = groups(items)

    assert group["1"] == group["2"] == group["3"] != group["4"]


def test_each_group_counts_once_per_side_at_its_largest_contribution():
    items = [_label("new"), _label("old", same_as="new", age=5), _label("other", "game_context")]
    labels = _labels(["new", "old"], ["old", "other"], items)

    score_a, score_b = scores(labels, SCORING).values()

    assert score_a == pytest.approx(4 - 0.25)  # one group: the fresher counts, the repeat is penalized
    assert score_b == pytest.approx(2 + 1)


def test_shared_items_cancel():
    items = [_label("shared"), _label("only-a", "unrelated"), _label("only-b", "own_offense", age=5)]
    labels = _labels(["shared", "only-a"], ["only-b", "shared"], items)

    score_a, score_b = scores(labels, SCORING).values()

    assert score_b - score_a == pytest.approx(1.5 + 0.5)
    assert scored_winner(labels, "a", "b", SCORING) == "b"


def test_differences_within_tie_margin_are_a_tie():
    def pair(y_age):
        return _labels(["x"], ["y"], [_label("x", "game_context"), _label("y", "game_context", age=y_age)])

    assert scored_winner(pair(1), "a", "b", SCORING) == "tie"  # 1 vs 0.87
    assert scored_winner(pair(5), "a", "b", SCORING) == "a"  # 1 vs 0.5


def test_identical_sides_are_a_tie_without_labels():
    labels = _labels(["x"], ["x"], [])

    assert scores(labels, SCORING) == {"a": 0, "b": 0}
    assert scored_winner(labels, "a", "b", SCORING) == "tie"


def test_without_decay_every_item_scores_its_weight():
    labels = _labels(["x"], ["y"], [_label("x", "player_role", age=10), _label("y", "own_offense")])

    assert scores(labels, SCORING, decay=False) == {"a": 4, "b": 3}
    assert scores(labels, SCORING) == {"a": 1, "b": 3}


def test_each_repeat_within_a_list_is_penalized_once_and_not_decayed():
    items = [_label("1"), _label("2", same_as="1", age=10), _label("3", same_as="2", age=10), _label("4")]
    labels = _labels(["1", "2", "3"], ["2", "4"], items)

    assert redundant(labels) == {"a": 2, "b": 0}  # B's 2 and 4 are different news
    score_a, score_b = scores(labels, SCORING).values()
    assert score_a == pytest.approx(4 - 0.5)
    assert score_b == pytest.approx(4 * 0.25 + 4)
    assert scores(labels, SCORING, decay=False)["a"] == pytest.approx(4 - 0.5)


def test_three_configs_score_independently_and_compare_pairwise():
    items = [_label("x"), _label("y", "own_offense"), _label("z", "unrelated")]
    labels = SampleLabels(
        gsis_id="g", cutoff=CUTOFF.isoformat(), lists={"a": ["x"], "b": ["y"], "c": ["x", "z"]},
        shown_order=["x", "y", "z"], items=items,
    )

    assert scores(labels, SCORING) == {"a": 4, "b": 3, "c": 3.5}
    assert scored_winner(labels, "a", "c", SCORING) == "a"
    assert scored_winner(labels, "b", "c", SCORING) == "c"


def test_configs_with_the_same_list_tie_even_when_others_differ():
    labels = SampleLabels(
        gsis_id="g", cutoff=CUTOFF.isoformat(), lists={"a": ["x"], "b": ["x"], "c": ["y"]},
        shown_order=["x", "y"], items=[_label("x"), _label("y", "unrelated")],
    )

    assert not labels.identical
    assert scored_winner(labels, "a", "b", SCORING) == "tie"
