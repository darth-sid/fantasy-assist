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
from evals.llm_judge.review import Review, Unit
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

    def run_per_category(self, run_dir: Path, per_category: int) -> list[ItemAgreement]:
        """Like run, but draws per_category items for each judge category (those already recorded count),
        shuffled together; a category with fewer takes all of them."""
        store, pool, done = self.pending(run_dir)
        judge = {(labels.gsis_id, item.doc_id): item.category for labels in store.labels() for item in labels.items}
        recorded = Counter(judge[key] for key in done)
        by_category: dict[str, list[Unit]] = {category: [] for category in CATEGORIES}
        for entry in pool:
            by_category[judge[entry[1]]].append(entry)
        chosen = []
        for category, entries in by_category.items():
            self.rng.shuffle(entries)
            if recorded[category] + len(entries) < per_category:
                print(f"{category}: only {recorded[category] + len(entries)} items, fewer than {per_category}; "
                      f"checking all of them")
            chosen += entries[: max(per_category - recorded[category], 0)]
        self.rng.shuffle(chosen)
        return self.ask_through(store, chosen, len(done), len(done) + len(chosen))

    def load(self, store: RunStore) -> list[ItemAgreement]:
        return store.agreements()

    def append(self, store: RunStore, record: ItemAgreement) -> None:
        store.append_agreements([record])


def summary_lines(records: list[ItemAgreement], labels: list[SampleLabels]) -> list[str]:
    """Category agreement with a Wilson 95% CI, counts of your category vs the judge's, then agreement
    per judge category."""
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
    lines.append("Agreement by judge category:")
    for category in CATEGORIES:
        total = sum(count for (_, llm), count in pairs.items() if llm == category)
        detail = f"{pairs[(category, category)] / total:.0%} of {total}" if total else "no items"
        lines.append(f"  {category:<18}{detail}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.agreement")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument("-n", type=int, help="how many items to label in total, at random (default 20)")
    parser.add_argument(
        "--per-category", type=int, help="label this many items for each judge category, so rare ones get checked"
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config for the news store")
    args = parser.parse_args()

    if args.per_category is not None and args.n is not None:
        parser.error("-n and --per-category can't be combined")
    check = AgreementCheck(load_config(args.config))
    if args.per_category is not None:
        records = check.run_per_category(args.run, args.per_category)
    else:
        records = check.run(args.run, 20 if args.n is None else args.n)
    print()
    print("\n".join(summary_lines(records, RunStore.open(args.run).labels())))


if __name__ == "__main__":
    main()
