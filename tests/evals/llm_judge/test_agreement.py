import random
from collections import Counter

import pytest

from evals.core.models import ItemAgreement
from evals.llm_judge.agreement import AgreementCheck, summary_lines
from tests.evals.helpers import SAMPLES
from ffassistant.ingest.store import NewsStore
from tests.evals.llm_judge.helpers import A_WINS, B_WINS, labeled, llm_run, news_item
from tests.helpers import with_news_dir


def _check(tmp_path, keys, seed=0):
    presses = iter(keys)
    return AgreementCheck(with_news_dir(tmp_path / "news"), read_key=lambda: next(presses), rng=random.Random(seed))


def test_one_item_at_a_time_as_the_judge_saw_it(monkeypatch, tmp_path, capsys):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], A_WINS)])

    records = _check(tmp_path, ["1", "5"]).run(run, n=2)

    out = capsys.readouterr().out
    assert "Joe Burrow (CIN QB), Week 11 vs PIT\n\nCIN offense starters" in out
    assert "  LCB Joey Porter Jr.: 10 games — Out (Knee)\n\n1. espn: Title " in out
    assert "1 player_role   2 own_offense" in out
    # Blind: no labels, reasons, sides, or dates.
    assert "why" not in out and "FIRST" not in out and "2026-11-18" not in out
    assert {r.doc_id for r in records} == {"a-item", "b-item"}
    assert (run / "agreement.jsonl").exists()


def test_records_the_category_picked(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], A_WINS)])

    [record] = _check(tmp_path, ["x", "3"]).run(run, n=1)

    assert record.human == "opponent_defense"


def test_shared_items_and_identical_pairs_are_never_drawn(monkeypatch, tmp_path):
    shared = labeled(SAMPLES[0], {"a-item": "unrelated", "b-item": "unrelated"}, a=["a-item", "b-item"], b=["b-item"])
    identical = labeled(SAMPLES[1], {}, a=["x"], b=["x"])
    run = llm_run(monkeypatch, tmp_path, [shared, identical])

    records = _check(tmp_path, ["1"] * 5).run(run, n=5)

    assert [(r.gsis_id, r.doc_id) for r in records] == [("00-1", "a-item")]


def test_missing_stored_item_skips_the_pair(monkeypatch, tmp_path):
    gone = labeled(SAMPLES[0], {"gone": "unrelated", "b-item": "unrelated"}, a=["gone"])
    run = llm_run(monkeypatch, tmp_path, [gone, labeled(SAMPLES[1], B_WINS)])

    records = _check(tmp_path, ["1"] * 4).run(run, n=4)

    assert {r.gsis_id for r in records} == {SAMPLES[1].gsis_id}


def test_resume_continues_toward_n_without_repeats(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], A_WINS), labeled(SAMPLES[1], B_WINS)])

    assert len(_check(tmp_path, ["1", "q"]).run(run, n=4)) == 1
    records = _check(tmp_path, ["2"] * 3).run(run, n=4)

    assert len({(r.gsis_id, r.doc_id) for r in records}) == 4
    assert _check(tmp_path, []).run(run, n=4) == records


def test_human_run_is_refused(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [], judge_model=None)

    with pytest.raises(ValueError, match="not an LLM-labeled run"):
        _check(tmp_path, []).run(run, n=1)


def test_summary_rate_and_confusion_table():
    labels = [labeled(SAMPLES[0], A_WINS), labeled(SAMPLES[1], B_WINS)]
    records = [
        ItemAgreement(gsis_id="00-1", doc_id="a-item", human="player_role"),
        ItemAgreement(gsis_id="00-1", doc_id="b-item", human="unrelated"),
        ItemAgreement(gsis_id="00-2", doc_id="a-item", human="unrelated"),
        ItemAgreement(gsis_id="00-2", doc_id="b-item", human="own_offense"),
    ]

    lines = summary_lines(records, labels)

    assert lines[0].startswith("Category agreement: 75% of 4 items")
    assert lines[1] == "  you \\ judge       role   offense   defense   context unrelated"
    assert lines[2] == "  role                 1         0         0         0         0"
    assert lines[3] == "  offense              1         0         0         0         0"
    assert lines[6] == "  unrelated            0         0         0         0         2"


def _many(tmp_path, monkeypatch, per_sample):
    """Run with one sample per category list: sample i gets items named <i>-<n> in the given categories."""
    labels = []
    for sample, categories in zip(SAMPLES, per_sample):
        labels.append(labeled(sample, categories, a=list(categories), b=[]))
    run = llm_run(monkeypatch, tmp_path, labels)
    with NewsStore(tmp_path / "news") as store:
        store.add_items([news_item(d) for categories in per_sample for d in categories])
    return run


def test_per_category_draws_n_of_each_and_reports_short_categories(monkeypatch, tmp_path, capsys):
    run = _many(tmp_path, monkeypatch, [
        {"r1": "player_role", "r2": "player_role", "r3": "player_role", "u1": "unrelated"},
        {"r4": "player_role", "u2": "unrelated", "o1": "own_offense"},
    ])

    records = _check(tmp_path, ["1"] * 20).run_per_category(run, 2)

    by_judge = Counter({"r": 0, "u": 0, "o": 0})
    for record in records:
        by_judge[record.doc_id[0]] += 1
    assert by_judge == {"r": 2, "u": 2, "o": 1}
    out = capsys.readouterr().out
    assert "own_offense: only 1 items, fewer than 2; checking all of them" in out
    assert "opponent_defense: only 0 items, fewer than 2; checking all of them" in out
    assert "player_role: only" not in out


def test_per_category_resume_counts_what_is_recorded(monkeypatch, tmp_path):
    run = _many(tmp_path, monkeypatch, [{"r1": "player_role", "r2": "player_role", "r3": "player_role"}, {}])

    assert len(_check(tmp_path, ["1", "q"]).run_per_category(run, 2)) == 1
    records = _check(tmp_path, ["1"] * 5).run_per_category(run, 2)

    assert len({r.doc_id for r in records}) == 2


def test_n_still_draws_at_random_across_categories(monkeypatch, tmp_path):
    run = _many(tmp_path, monkeypatch, [{"r1": "player_role", "u1": "unrelated"}, {}])

    assert len(_check(tmp_path, ["1"] * 5).run(run, n=2)) == 2


def test_summary_adds_agreement_per_judge_category():
    labels = [labeled(SAMPLES[0], A_WINS), labeled(SAMPLES[1], B_WINS)]
    records = [
        ItemAgreement(gsis_id="00-1", doc_id="a-item", human="player_role"),  # judge: player_role
        ItemAgreement(gsis_id="00-1", doc_id="b-item", human="own_offense"),  # judge: unrelated
        ItemAgreement(gsis_id="00-2", doc_id="b-item", human="game_context"),  # judge: player_role
    ]

    lines = summary_lines(records, labels)

    assert lines[lines.index("Agreement by judge category:") + 1:] == [
        "  player_role       50% of 2",
        "  own_offense       no items",
        "  opponent_defense  no items",
        "  game_context      no items",
        "  unrelated         0% of 1",
    ]
