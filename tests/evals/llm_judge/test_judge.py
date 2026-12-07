import json
import random
import re

import pytest

from evals.core.models import ItemLabel, RunMeta, SampleLabels
from evals.llm_judge.judge import (
    MAX_TOKENS,
    RUBRIC,
    RUBRIC_VERSION,
    ItemVerdict,
    JudgeLabels,
    LLMJudge,
    Recheck,
    check_labels,
    label_agreement,
    recheck_lines,
)
from ffassistant.clients.llm_client import LLMClient, StructuredResponse
from ffassistant.ingest.store import NewsStore
from tests.evals.helpers import CFG, CFG_B, SAMPLES, stub_retrieval
from tests.evals.llm_judge.helpers import news_item
from tests.helpers import with_news, with_news_dir

META = RunMeta(
    samples="s.jsonl", configs={"a": {}, "b": {}}, judge_model="judge-model", rubric_version=RUBRIC_VERSION
)
IDS = {"bm25": ["a-item", "shared"], "recency": ["shared", "b-item"]}


def _items(content: str) -> list[tuple[int, str]]:
    return [(int(n), text) for n, text in re.findall(r"^(\d+)\. (.*)$", content, re.MULTILINE)]


def by_title(items):
    """player_role for a-items, unrelated otherwise; no same_as."""
    return [
        ItemVerdict(id=i, category="player_role" if "a-item" in text else "unrelated", same_as=None, reason="r")
        for i, text in items
    ]


class FakeLabeler(LLMClient):
    """Labels with policy(numbered items) -> list[ItemVerdict]; records how it was called."""

    def __init__(self, policy):
        self.policy = policy
        self.requests = []
        self.mode = None

    def query(self, request):
        verdicts = self.policy(_items(request.user_content))
        if verdicts == "error":
            raise RuntimeError("judge down")
        return StructuredResponse(parsed=JudgeLabels(items=verdicts), usage=None)

    def query_many(self, requests, workers=8, progress=False):
        self.mode = self.mode or "sync"
        self.requests.extend(requests)
        self.progress = progress
        return super().query_many(requests, workers)

    def query_batch(self, requests, job_file=None):
        self.mode = "batch"
        self.job_file = job_file
        return self.query_many(requests)


def _run(monkeypatch, tmp_path, policy=by_title, ids=IDS, sync=False, run="run", meta=META):
    stub_retrieval(monkeypatch, ids)
    client = FakeLabeler(policy)
    results = LLMJudge({"a": CFG, "b": CFG_B}, meta, client).run(SAMPLES, tmp_path / run, sync=sync)
    return results, client


def test_one_request_per_sample_with_every_item_once(monkeypatch, tmp_path):
    _, client = _run(monkeypatch, tmp_path)

    assert len(client.requests) == 2
    request = client.requests[0]
    assert (request.model, request.max_tokens, request.system[0].text) == ("judge-model", MAX_TOKENS, RUBRIC)
    assert sorted(text for _, text in _items(request.user_content)) == [
        "espn: Title a-item", "espn: Title b-item", "espn: Title shared",
    ]
    assert request.user_content.startswith("Joe Burrow (CIN QB), Week 11 vs PIT\n")


def test_roster_context_sits_between_header_and_items(monkeypatch, tmp_path):
    _, client = _run(monkeypatch, tmp_path)

    content = client.requests[0].user_content
    header, season, items = content.split("\n\n")
    assert header == "Joe Burrow (CIN QB), Week 11 vs PIT"
    assert season.splitlines() == [
        "CIN offense starters, Joe Burrow is QB1 (depth chart 2026-11-19):",
        "  WR1 Parker Washington: 15.0 PPR pts/g in 10 games",
        "PIT defense starters (depth chart 2026-11-19):",
        "  LCB Joey Porter Jr.: 10 games — Out (Knee)",
    ]
    assert items.startswith("1. espn: Title ")


def test_judge_input_has_no_dates_or_sides(monkeypatch, tmp_path):
    _, client = _run(monkeypatch, tmp_path)

    content = client.requests[0].user_content
    assert "2026-11-18" not in content  # the items' publish date
    assert not {"FIRST", "SECOND", "IN BOTH", "a.yaml", "bm25"} & set(content.split())


def test_shuffle_is_seeded_per_sample(monkeypatch, tmp_path):
    first, _ = _run(monkeypatch, tmp_path)
    again, _ = _run(monkeypatch, tmp_path, run="again")

    assert [r.shown_order for r in first] == [r.shown_order for r in again]
    union = ["a-item", "shared", "b-item"]
    expected = union.copy()
    random.Random(SAMPLES[0].gsis_id).shuffle(expected)
    assert first[0].shown_order == expected


def test_labels_are_stored_by_doc_id_with_same_as_converted(monkeypatch, tmp_path):
    def second_repeats_first(items):
        return [ItemVerdict(id=i, category="own_offense", same_as=1 if i == 2 else None, reason="r") for i, _ in items]

    [record, _] = _run(monkeypatch, tmp_path, second_repeats_first)[0]

    assert [item.doc_id for item in record.items] == record.shown_order
    assert record.items[1].same_as_doc_id == record.shown_order[0]
    assert record.lists == {"a": IDS["bm25"], "b": IDS["recency"]}
    line = json.loads((tmp_path / "run" / "labels.jsonl").read_text().splitlines()[0])
    assert set(line) == {"gsis_id", "cutoff", "lists", "shown_order", "items"}
    assert set(line["items"][0]) == {"doc_id", "published_at", "category", "same_as_doc_id", "reason"}
    assert line["items"][0]["published_at"] == "2026-11-18T15:00:00+00:00"  # from the item, never shown


def test_samples_where_every_list_is_the_same_are_not_sent(monkeypatch, tmp_path):
    results, client = _run(monkeypatch, tmp_path, ids={"bm25": ["x"], "recency": ["x"]})

    assert client.requests == []
    assert [(r.identical, r.items, r.shown_order) for r in results] == [(True, [], [])] * 2


def test_failed_calls_are_not_recorded_and_retried(monkeypatch, tmp_path, capsys):
    results, _ = _run(monkeypatch, tmp_path, lambda items: "error")
    assert results == []
    assert "judge down" in capsys.readouterr().out

    results, client = _run(monkeypatch, tmp_path)
    assert len(client.requests) == 2 and len(results) == 2


def test_invalid_labels_are_not_recorded_and_retried(monkeypatch, tmp_path, capsys):
    results, _ = _run(monkeypatch, tmp_path, lambda items: by_title(items)[:-1])
    assert results == []
    assert "ids missing" in capsys.readouterr().out

    results, _ = _run(monkeypatch, tmp_path)
    assert len(results) == 2


def test_batch_by_default_sync_on_request(monkeypatch, tmp_path):
    _, batch_client = _run(monkeypatch, tmp_path)
    _, sync_client = _run(monkeypatch, tmp_path, sync=True, run="sync-run")

    assert batch_client.mode == "batch" and batch_client.job_file == tmp_path / "run" / "batch_id"
    assert sync_client.mode == "sync" and sync_client.progress


def test_rerun_skips_labeled_samples(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path)
    results, client = _run(monkeypatch, tmp_path)

    assert client.requests == []
    assert len(results) == 2


def test_rerun_with_another_rubric_is_refused(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="new run directory"):
        _run(monkeypatch, tmp_path, meta=META.model_copy(update={"rubric_version": "other"}))


def _verdict(*pairs):
    return JudgeLabels(items=[ItemVerdict(id=i, category="unrelated", same_as=s, reason="r") for i, s in pairs])


@pytest.mark.parametrize(
    "verdict, problem",
    [
        (_verdict((1, None), (2, None), (3, None)), None),
        (_verdict((1, None), (3, None)), "ids missing [2]"),
        (_verdict((1, None), (2, None), (2, None)), "repeated [2]"),
        (_verdict((1, None), (2, None), (3, None), (4, None)), "unknown [4]"),
        (_verdict((1, None), (2, 2), (3, None)), "item 2 has same_as 2"),
        (_verdict((1, None), (2, None), (3, 7)), "item 3 has same_as 7"),
    ],
)
def test_check_labels(verdict, problem):
    result = check_labels(verdict, 3)

    assert result is None if problem is None else problem in result


def _labels(shown, categories, same_as=None):
    same_as = same_as or {}
    items = [
        ItemLabel(doc_id=d, published_at="p", category=c, same_as_doc_id=same_as.get(d), reason="r")
        for d, c in zip(shown, categories)
    ]
    return SampleLabels(gsis_id="x", cutoff="c", lists={"a": shown, "b": []}, shown_order=shown, items=items)


def test_label_agreement_counts_categories_and_item_pairs():
    shown = ["1", "2", "3"]
    stored = _labels(shown, ["player_role", "unrelated", "unrelated"], {"2": "1"})
    fresh = _labels(shown[::-1], ["player_role", "unrelated", "game_context"][::-1])

    result = label_agreement([(stored, fresh)])

    # Item 3 changed category; the 1-2 group was split, while 1-3 and 2-3 stayed apart.
    assert result == Recheck(
        pairs=1, items=3, same_category=2, item_pairs=3, same_grouping=2, linked_either=1, linked_both=0
    )
    assert recheck_lines(result) == [
        "Recheck (1 pairs re-labeled):",
        "  category agreement: 67% of 3 items",
        "  grouping agreement: 67% of 3 item pairs",
        "  link agreement (the informative one): 0% of 1 item pairs grouped together in either labeling",
    ]


def test_link_agreement_is_shared_links_over_links_in_either_labeling():
    shown = ["1", "2", "3", "4"]
    cats = ["unrelated"] * 4
    stored = _labels(shown, cats, {"2": "1", "4": "3"})  # links 1-2 and 3-4
    fresh = _labels(shown, cats, {"2": "1", "3": "1"})  # groups 1-2-3: links 1-2, 1-3, 2-3

    result = label_agreement([(stored, fresh)])

    assert (result.linked_either, result.linked_both) == (4, 1)
    assert "  link agreement (the informative one): 25% of 4 item pairs grouped together in either labeling" in (
        recheck_lines(result)
    )


def test_link_agreement_without_any_links_says_so():
    shown = ["1", "2"]

    result = label_agreement([(_labels(shown, ["unrelated"] * 2), _labels(shown, ["unrelated"] * 2))])

    assert recheck_lines(result)[-1] == "  link agreement: no items were grouped together in either labeling"


def _recheck_setup(monkeypatch, tmp_path):
    news_dir = tmp_path / "news"
    with NewsStore(news_dir) as store:
        store.add_items([news_item(d) for d in ("a-item", "shared", "b-item")])
    cfg_a, cfg_b = with_news_dir(news_dir), with_news_dir(news_dir, CFG_B)
    stub_retrieval(monkeypatch, IDS)
    LLMJudge({"a": cfg_a, "b": cfg_b}, META, FakeLabeler(by_title)).run(SAMPLES, tmp_path / "run")
    return cfg_a, cfg_b


def test_recheck_relabels_with_a_fresh_shuffle_without_overwriting(monkeypatch, tmp_path):
    cfg_a, cfg_b = _recheck_setup(monkeypatch, tmp_path)
    before = (tmp_path / "run" / "labels.jsonl").read_text()
    client = FakeLabeler(by_title)

    result = LLMJudge({"a": cfg_a, "b": cfg_b}, META, client, rng=random.Random(1)).recheck(
        SAMPLES, tmp_path / "run", n=1
    )

    assert len(client.requests) == 1 and client.job_file is None
    assert (result.pairs, result.items, result.same_category) == (1, 3, 3)
    assert result.same_grouping == result.item_pairs == 3
    assert (tmp_path / "run" / "labels.jsonl").read_text() == before


def test_recheck_reports_disagreement(monkeypatch, tmp_path):
    cfg_a, cfg_b = _recheck_setup(monkeypatch, tmp_path)

    def all_unrelated(items):
        return [ItemVerdict(id=i, category="unrelated", same_as=None, reason="r") for i, _ in items]

    judge = LLMJudge({"a": cfg_a, "b": cfg_b}, META, FakeLabeler(all_unrelated), rng=random.Random(0))
    result = judge.recheck(SAMPLES, tmp_path / "run", n=5)

    assert (result.pairs, result.items, result.same_category) == (2, 6, 4)  # each pair's a-item changed


def test_three_configs_are_labeled_in_one_call_over_their_union(monkeypatch, tmp_path):
    ids = {"bm25": ["a-item", "shared"], "recency": ["shared", "b-item"], "dense": ["c-item"]}
    stub_retrieval(monkeypatch, ids)
    client = FakeLabeler(by_title)
    cfgs = {"bm25": CFG, "recency": CFG_B, "dense": with_news(ranker="dense")}

    [record, _] = LLMJudge(cfgs, META.model_copy(update={"configs": {n: {} for n in cfgs}}), client).run(
        SAMPLES, tmp_path / "run"
    )

    assert len(client.requests) == 2  # one per sample, not per pair of configs
    assert sorted(record.shown_order) == ["a-item", "b-item", "c-item", "shared"]
    assert record.lists == ids


def test_a_spec_run_draws_samples_once_then_labels_and_reports(monkeypatch, tmp_path, capsys):
    import sys

    import evals.core.run_store as run_store_module
    import evals.llm_judge.judge as judge_module

    spec = tmp_path / "rankers.yaml"
    spec.write_text("week: 11\nrecheck: 0\nconfigs:\n  bm25: {news: {ranker: bm25}}\n  recency: {news: {ranker: recency}}\n")
    stub_retrieval(monkeypatch, IDS)
    drawn = []
    monkeypatch.setattr(run_store_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(judge_module, "draw_samples", lambda cfg, week, n, seed, min_ppg: drawn.append(week) or SAMPLES)
    monkeypatch.setattr(judge_module, "get_llm_client", lambda llm: FakeLabeler(by_title))
    monkeypatch.setattr(sys, "argv", ["evals.llm_judge", str(spec)])

    judge_module.main()
    judge_module.main()  # resumes: same samples, nothing left to label

    run = tmp_path / "runs" / "rankers"
    assert drawn == [11]
    assert (run / "samples.jsonl").exists() and len((run / "labels.jsonl").read_text().splitlines()) == 2
    assert json.loads((run / "meta.json").read_text())["configs"] == {
        "bm25": {"news": {"ranker": "bm25"}}, "recency": {"news": {"ranker": "recency"}}
    }
    assert "baseline bm25" in capsys.readouterr().out


def test_a_spec_run_reports_every_pair_with_full(monkeypatch, tmp_path, capsys):
    import sys

    import evals.core.run_store as run_store_module
    import evals.llm_judge.judge as judge_module

    spec = tmp_path / "rankers.yaml"
    spec.write_text(
        "week: 11\nrecheck: 0\nconfigs:\n  bm25: {news: {ranker: bm25}}\n"
        "  recency: {news: {ranker: recency}}\n  dense: {news: {ranker: dense}}\n"
    )
    stub_retrieval(monkeypatch, {**IDS, "dense": IDS["bm25"]})
    monkeypatch.setattr(run_store_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(judge_module, "draw_samples", lambda cfg, week, n, seed, min_ppg: SAMPLES)
    monkeypatch.setattr(judge_module, "get_llm_client", lambda llm: FakeLabeler(by_title))

    monkeypatch.setattr(sys, "argv", ["evals.llm_judge", str(spec)])
    judge_module.main()
    assert "Holm-adjusted across 2 comparisons" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["evals.llm_judge", str(spec), "--full"])
    judge_module.main()
    assert "Holm-adjusted across 3 comparisons" in capsys.readouterr().out
