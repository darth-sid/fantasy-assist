"""Fixtures for checking an LLM-judged run: a run directory with judgments, samples, and stored news."""

from evals.models import LLMJudgment, RunMeta
from evals.run_store import RunStore, write_samples
from ffassistant.ingest.store import NewsStore
from ffassistant.ingest.models import NewsItem
from tests.evals.helpers import NOW, SAMPLES, stub_retrieval


def news_item(doc_id: str) -> NewsItem:
    stamp = NOW.isoformat(timespec="seconds")
    return NewsItem(
        doc_id=doc_id, url=f"https://x/{doc_id}", source="espn", title=f"Title {doc_id}",
        summary="", published_at=stamp, fetched_at=stamp, raw={},
    )


def judgment(sample, winner: str, a=("a-item",), b=("b-item",), reason="r") -> LLMJudgment:
    return LLMJudgment(
        gsis_id=sample.gsis_id, cutoff=NOW.isoformat(), a=list(a), b=list(b), winner=winner, reason=reason
    )


def llm_run(monkeypatch, tmp_path, judgments, judge_model="m"):
    stub_retrieval(monkeypatch, {})
    samples = tmp_path / "samples.jsonl"
    write_samples(samples, SAMPLES)
    run = tmp_path / "run"
    meta = RunMeta(samples=str(samples), a_config="a.yaml", b_config="b.yaml", judge_model=judge_model)
    RunStore.create(run, meta).append_judgments(judgments)
    with NewsStore(tmp_path / "news") as news_store:
        news_store.add_items([news_item("a-item"), news_item("b-item")])
    return run
