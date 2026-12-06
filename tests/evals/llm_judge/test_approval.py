import random
from datetime import timedelta

from evals.llm_judge.approval import ApprovalCheck, summary_lines
from evals.core.models import ApprovalJudgment
from tests.evals.helpers import SAMPLES
from tests.evals.helpers import NOW
from ffassistant.ingest.store import NewsStore
from tests.evals.llm_judge.helpers import A_WINS, B_WINS, SCORING, labeled, llm_run, news_item
from tests.helpers import with_news_dir


def _check(tmp_path, keys, seed=0):
    presses = iter(keys)
    return ApprovalCheck(
        with_news_dir(tmp_path / "news"), read_key=lambda: next(presses), rng=random.Random(seed), scoring=SCORING
    )


def _seed_showing_first(name, names=("a", "b")):
    return next(seed for seed in range(100) if random.Random(seed).sample(list(names), len(names))[0] == name)


def test_shows_each_items_label_group_reason_and_the_scores(monkeypatch, tmp_path, capsys):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], A_WINS)])

    [record] = _check(tmp_path, ["y"], seed=_seed_showing_first("a")).run(run, n=1)

    out = capsys.readouterr().out
    assert "CIN offense starters, Joe Burrow is QB1" in out  # the roster context the judge saw
    assert "[1] player_role, group 1, 0.0 days old, 4 -> 4.00: Title a-item\n      why a-item" in out
    assert "[2] unrelated, group 2, 0.0 days old, -0.5 -> -0.50: Title b-item\n      why b-item" in out
    assert (
        "LIST 1: raw_score=4.00 recency_adjusted=4.00 redundant=0\n"
        "LIST 2: raw_score=-0.50 recency_adjusted=-0.50 redundant=0\nBest: LIST 1"
    ) in out
    assert "y acceptable   n not acceptable" in out
    assert record == ApprovalJudgment(gsis_id="00-1", approved=True)
    assert (run / "approval.jsonl").exists()


def test_displayed_order_is_random_and_labels_follow_it(monkeypatch, tmp_path, capsys):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], A_WINS)])

    _check(tmp_path, ["y"], seed=_seed_showing_first("b")).run(run, n=1)

    out = capsys.readouterr().out
    assert out.index("--- LIST 1 ---") < out.index("Title b-item") < out.index("--- LIST 2 ---")
    assert "[1] unrelated, group 1, 0.0 days old" in out
    assert "[2] player_role, group 2, 0.0 days old" in out
    assert "LIST 2: raw_score=4.00 recency_adjusted=4.00 redundant=0\nLIST 1: raw_score=-0.50" in out
    assert "Best: LIST 2" in out


def test_shared_items_and_same_news_groups(monkeypatch, tmp_path, capsys):
    record = labeled(SAMPLES[0], {"a-item": "player_role", "b-item": "player_role"}, a=["a-item", "b-item"], b=["b-item"])
    record.items[0].same_as_doc_id = "b-item"
    run = llm_run(monkeypatch, tmp_path, [record])

    _check(tmp_path, ["n"], seed=_seed_showing_first("a")).run(run, n=1)

    out = capsys.readouterr().out
    assert "[ALL] player_role, group 1, 0.0 days old, 4 -> 4.00: Title b-item" in out
    assert "[1] player_role, group 1, 0.0 days old, 4 -> 4.00: Title a-item" in out
    # LIST 1 repeats the shared story: 4 - 0.25 against LIST 2's 4 is within the tie margin.
    assert "LIST 2: raw_score=4.00 recency_adjusted=4.00 redundant=0" in out
    assert "LIST 1: raw_score=3.75 recency_adjusted=3.75 redundant=1" in out
    assert "Best: LIST 2, LIST 1 (tied)" in out


def test_decay_is_shown_per_item_and_in_the_totals(monkeypatch, tmp_path, capsys):
    record = labeled(SAMPLES[0], {"a-item": "player_role", "b-item": "own_offense"})
    stale = (NOW - timedelta(days=10)).isoformat()
    record.items[0].published_at = stale
    run = llm_run(monkeypatch, tmp_path, [record])

    _check(tmp_path, ["y"], seed=_seed_showing_first("a")).run(run, n=1)

    out = capsys.readouterr().out
    assert "[1] player_role, group 1, 10.0 days old, 4 -> 1.00: Title a-item" in out
    assert "[2] own_offense, group 2, 0.0 days old, 3 -> 3.00: Title b-item" in out
    # Decay flips the decision: the stale player news loses to fresh teammate news.
    assert "LIST 2: raw_score=3.00 recency_adjusted=3.00 redundant=0\nLIST 1: raw_score=4.00 recency_adjusted=1.00" in out
    assert "Best: LIST 2" in out


def test_three_lists_are_shown_and_ranked(monkeypatch, tmp_path, capsys):
    categories = {"a-item": "player_role", "b-item": "unrelated", "c-item": "own_offense"}
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], categories, c=["c-item"])])
    with NewsStore(tmp_path / "news") as store:
        store.add_items([news_item("c-item")])
    names = ("a", "b", "c")
    seed = next(s for s in range(100) if random.Random(s).sample(list(names), 3) == ["c", "a", "b"])

    _check(tmp_path, ["y"], seed=seed).run(run, n=1)

    out = capsys.readouterr().out
    assert "--- IN EVERY LIST ---" in out and "--- LIST 3 ---" in out
    assert "[1] own_offense, group 1, 0.0 days old, 3 -> 3.00: Title c-item" in out
    assert (
        "LIST 2: raw_score=4.00 recency_adjusted=4.00 redundant=0\n"
        "LIST 1: raw_score=3.00 recency_adjusted=3.00 redundant=0\n"
        "LIST 3: raw_score=-0.50 recency_adjusted=-0.50 redundant=0\nBest: LIST 2"
    ) in out


def test_n_records_not_acceptable_and_other_keys_are_ignored(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], B_WINS)])

    [record] = _check(tmp_path, ["left", "x", "n"]).run(run, n=1)

    assert record.approved is False


def test_quit_stops_and_rerun_continues(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [labeled(SAMPLES[0], A_WINS), labeled(SAMPLES[1], B_WINS)])

    assert _check(tmp_path, ["y", "q"]).run(run, n=2) != []
    records = _check(tmp_path, ["n"]).run(run, n=2)

    assert sorted(r.gsis_id for r in records) == sorted(s.gsis_id for s in SAMPLES)


def test_summary_rate():
    records = [ApprovalJudgment(gsis_id=str(i), approved=i < 3) for i in range(4)]

    assert summary_lines(records)[0].startswith("Approved: 75% of 4 labelings")
