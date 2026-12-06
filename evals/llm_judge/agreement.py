"""Blind human labeling of random items from an LLM-labeled run, to measure agreement with the judge's categories."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from evals.core.models import CATEGORIES, ItemAgreement, SampleLabels
from evals.core.pairs import Retrieval, render_items
from evals.core.run_store import RunStore
from evals.core.stats import wilson_interval
from evals.core.tui import Prompt, ask
from evals.llm_judge.review import Review
from ffassistant.config import CONFIG_PATH, load_config

CATEGORY_PICK = Prompt(
    keys={**{str(i): name for i, name in enumerate(CATEGORIES, 1)}, "q": "quit"},
    help="   ".join(f"{i} {name}" for i, name in enumerate(CATEGORIES, 1)) + "   q quit",
)
_SHORT = {"player_role": "role", "own_offense": "offense", "opponent_defense": "defense",
          "game_context": "context", "unrelated": "unrelated"}


@dataclass
class AgreementCheck(Review):
    """You pick each item's category blind, seeing it as the judge did. Only items some list lacks are
    drawn, since an item in every list cancels in scoring and can't change a winner."""

    name = "agreement check"

    def keys(self, labels: SampleLabels) -> list[tuple[str, ...]]:
        everywhere = set.intersection(*(set(ids) for ids in labels.lists.values()))
        return [(labels.gsis_id, item.doc_id) for item in labels.items if item.doc_id not in everywhere]

    def key(self, record: ItemAgreement) -> tuple[str, ...]:
        return (record.gsis_id, record.doc_id)

    def ask(
        self, labels: SampleLabels, key: tuple[str, ...], retrieval: Retrieval, title: str
    ) -> ItemAgreement | None:
        doc_id = key[1]
        entry = next(e for e in retrieval.union() if e.doc_id == doc_id)
        choice = ask(title, render_items(retrieval, [entry]), CATEGORY_PICK, self.read_key)
        if choice == "quit":
            return None
        return ItemAgreement(gsis_id=labels.gsis_id, doc_id=doc_id, human=choice)

    def load(self, store: RunStore) -> list[ItemAgreement]:
        return store.agreements()

    def append(self, store: RunStore, record: ItemAgreement) -> None:
        store.append_agreements([record])


def summary_lines(records: list[ItemAgreement], labels: list[SampleLabels]) -> list[str]:
    """Category agreement with a Wilson 95% CI, then counts of your category vs the judge's."""
    if not records:
        return ["No agreement judgments yet."]
    judge = {(l.gsis_id, item.doc_id): item.category for l in labels for item in l.items}
    pairs = Counter((r.human, judge[(r.gsis_id, r.doc_id)]) for r in records)
    agreed = sum(count for (human, llm), count in pairs.items() if human == llm)
    low, high = wilson_interval(agreed, len(records))
    lines = [
        f"Category agreement: {agreed / len(records):.0%} of {len(records)} items "
        f"(95% CI {low:.0%} to {high:.0%})",
        "  you \\ judge " + "".join(f"{_SHORT[c]:>10}" for c in CATEGORIES),
    ]
    for human in CATEGORIES:
        cells = "".join(f"{pairs[(human, llm)]:>10}" for llm in CATEGORIES)
        lines.append(f"  {_SHORT[human]:<12}{cells}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.agreement")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument("-n", type=int, default=20, help="how many items to label in total")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config for the news store")
    args = parser.parse_args()

    records = AgreementCheck(load_config(args.config)).run(args.run, args.n)
    print()
    print("\n".join(summary_lines(records, RunStore.open(args.run).labels())))


if __name__ == "__main__":
    main()
