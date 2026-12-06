"""Fixtures for checking an LLM-labeled run: a run directory with labels, samples, and stored news."""

from evals.core.models import ItemLabel, RunMeta, SampleLabels
from evals.core.run_store import RunStore, write_samples
from evals.llm_judge.scoring import Scoring, Weights
from ffassistant.ingest.models import NewsItem
from ffassistant.ingest.store import NewsStore
from tests.evals.helpers import NOW, SAMPLES, stub_retrieval

SCORING = Scoring(
    weights=Weights(player_role=4, own_offense=3, opponent_defense=2, game_context=1, unrelated=-0.5),
    half_life_days=5,
    tie_margin=0.25,
    redundancy_penalty=-0.25,
)


def news_item(doc_id: str) -> NewsItem:
    stamp = NOW.isoformat(timespec="seconds")
    return NewsItem(
        doc_id=doc_id, url=f"https://x/{doc_id}", source="espn", title=f"Title {doc_id}",
        summary="", published_at=stamp, fetched_at=stamp, raw={},
    )


def labeled(sample, categories: dict[str, str], a=("a-item",), b=("b-item",), **more) -> SampleLabels:
    """Labels for configs a and b (and any more, name=doc_ids) whose items get the given categories."""
    items = [
        ItemLabel(doc_id=d, published_at=NOW.isoformat(), category=c, same_as_doc_id=None, reason=f"why {d}")
        for d, c in categories.items()
    ]
    lists = {"a": list(a), "b": list(b), **{name: list(ids) for name, ids in more.items()}}
    return SampleLabels(
        gsis_id=sample.gsis_id, cutoff=NOW.isoformat(), lists=lists, shown_order=list(categories), items=items,
    )


A_WINS = {"a-item": "player_role", "b-item": "unrelated"}
B_WINS = {"a-item": "unrelated", "b-item": "player_role"}


def llm_run(monkeypatch, tmp_path, labels, judge_model="m"):
    stub_retrieval(monkeypatch, {})
    samples = tmp_path / "samples.jsonl"
    write_samples(samples, SAMPLES)
    run = tmp_path / "run"
    meta = RunMeta(samples=str(samples), configs={"a": {}, "b": {}}, judge_model=judge_model)
    RunStore.create(run, meta).append_labels(labels)
    with NewsStore(tmp_path / "news") as news_store:
        news_store.add_items([news_item("a-item"), news_item("b-item")])
    return run
