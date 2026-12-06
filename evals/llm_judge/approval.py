"""Human approval of a whole decision: see every config's list, each item's label, and the scores before
and after decay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from evals.core.models import ApprovalJudgment, SampleLabels
from evals.core.pairs import Retrieval, render_lists
from evals.core.run_store import RunStore
from evals.core.stats import wilson_interval
from evals.core.tui import Prompt, ask
from evals.llm_judge.review import Review
from evals.llm_judge.scoring import (
    SCORING_PATH,
    Scoring,
    age_days,
    contribution,
    groups,
    load_scoring,
    redundant,
    scores,
)
from ffassistant.config import CONFIG_PATH, load_config

APPROVE = Prompt(keys={"y": "yes", "n": "no", "q": "quit"}, help="y acceptable   n not acceptable   q quit")


def labels_text(labels: SampleLabels, retrieval: Retrieval, order: list[str], scoring: Scoring) -> str:
    """Each item's label, which displayed lists have it, group, age, and value before and after decay,
    then each list's totals before and after decay and redundant count, best first, and the best list.
    order is the config names in displayed order (LIST 1, LIST 2, ...)."""
    shown_as = {name: f"LIST {i}" for i, name in enumerate(order, 1)}
    titles = {entry.doc_id: entry.title for entry in retrieval.union()}
    holders = {
        item.doc_id: [i for i, name in enumerate(order, 1) if item.doc_id in labels.lists[name]]
        for item in labels.items
    }

    def where(doc_id: str) -> str:
        return "ALL" if len(holders[doc_id]) == len(order) else ",".join(map(str, holders[doc_id]))

    # Items every list has first (as shown above), then by the first list that has them, newest first.
    items = sorted(labels.items, key=lambda item: item.published_at, reverse=True)
    items.sort(key=lambda item: (len(holders[item.doc_id]) != len(order), holders[item.doc_id][:1]))

    group = groups(labels.items)
    numbers: dict[str, int] = {}
    lines = ["Judge's labels (a group is items it marked as the same news; each counts once per list):"]
    for item in items:
        number = numbers.setdefault(group[item.doc_id], len(numbers) + 1)
        age = age_days(labels, item)
        weight = contribution(item.category, 0, scoring)
        value = contribution(item.category, age, scoring)
        lines.append(
            f"  [{where(item.doc_id)}] {item.category}, group {number}, {age:.1f} days old, "
            f"{weight:g} -> {value:.2f}: {titles[item.doc_id]}"
        )
        lines.append(f"      {item.reason}")

    raw, adjusted, repeats = scores(labels, scoring, decay=False), scores(labels, scoring), redundant(labels)
    ranked = sorted(order, key=lambda name: adjusted[name], reverse=True)
    for name in ranked:
        lines.append(
            f"{shown_as[name]}: raw_score={raw[name]:.2f} recency_adjusted={adjusted[name]:.2f} "
            f"redundant={repeats[name]}"
        )
    best = [name for name in ranked if adjusted[ranked[0]] - adjusted[name] <= scoring.tie_margin]
    lines.append(f"Best: {', '.join(shown_as[name] for name in best)}" + (" (tied)" if len(best) > 1 else ""))
    return "\n".join(lines)


@dataclass
class ApprovalCheck(Review):
    """Not blind: you see the judge's labels and the scores they give, the lists in a random order."""

    name = "approval check"

    scoring: Scoring = field(kw_only=True)

    def keys(self, labels: SampleLabels) -> list[tuple[str, ...]]:
        return [(labels.gsis_id,)]

    def key(self, record: ApprovalJudgment) -> tuple[str, ...]:
        return (record.gsis_id,)

    def ask(
        self, labels: SampleLabels, key: tuple[str, ...], retrieval: Retrieval, title: str
    ) -> ApprovalJudgment | None:
        order = self.rng.sample(list(retrieval.lists), len(retrieval.lists))
        listed = render_lists(retrieval, order, [f"LIST {i}" for i in range(1, len(order) + 1)])
        roster = "\n".join(retrieval.roster_lines)
        body = f"{listed}\n\n{roster}\n\n{labels_text(labels, retrieval, order, self.scoring)}"
        answer = ask(title, body, APPROVE, self.read_key)
        if answer == "quit":
            return None
        return ApprovalJudgment(gsis_id=labels.gsis_id, approved=answer == "yes")

    def load(self, store: RunStore) -> list[ApprovalJudgment]:
        return store.approvals()

    def append(self, store: RunStore, record: ApprovalJudgment) -> None:
        store.append_approvals([record])


def summary_lines(records: list[ApprovalJudgment]) -> list[str]:
    """Approval rate with a Wilson 95% CI."""
    if not records:
        return ["No approval judgments yet."]
    approved = sum(r.approved for r in records)
    low, high = wilson_interval(approved, len(records))
    return [
        f"Approved: {approved / len(records):.0%} of {len(records)} labelings "
        f"(95% CI {low:.0%} to {high:.0%})"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.approval")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument("-n", type=int, default=20, help="how many labelings to review in total")
    parser.add_argument("--scoring", type=Path, default=SCORING_PATH, help="scoring file")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config for the news store")
    args = parser.parse_args()

    records = ApprovalCheck(load_config(args.config), scoring=load_scoring(args.scoring)).run(args.run, args.n)
    print()
    print("\n".join(summary_lines(records)))


if __name__ == "__main__":
    main()
