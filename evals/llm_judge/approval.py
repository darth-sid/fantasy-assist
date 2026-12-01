"""Human approval of a whole decision: see a pair, each item's label, and the scores before and after decay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from evals.llm_judge.review import Review
from evals.llm_judge.scoring import (
    SCORING_PATH,
    Scoring,
    age_days,
    contribution,
    groups,
    load_scoring,
    redundant,
    scored_winner,
    scores,
)
from evals.models import ApprovalJudgment, PairLabels, Side
from evals.pairs import Pair, other, render_pair
from evals.run_store import RunStore
from evals.stats import wilson_interval
from evals.tui import Prompt, ask
from ffassistant.config import CONFIG_PATH, load_config

APPROVE = Prompt(keys={"y": "yes", "n": "no", "q": "quit"}, help="y acceptable   n not acceptable   q quit")


def labels_text(labels: PairLabels, pair: Pair, first: Side, scoring: Scoring) -> str:
    """Each item's label, side (in displayed terms), group, age, and value before and after decay,
    then each list's total before and after decay, its redundant item count, and the decision."""
    shown_as = {first: "FIRST", other(first): "SECOND", "tie": "tie"}
    titles = {entry.doc_id: entry.title for entry in [*pair.a, *pair.b]}
    in_a, in_b = set(labels.a), set(labels.b)

    def where(doc_id: str) -> str:
        return "BOTH" if doc_id in in_a and doc_id in in_b else shown_as["a" if doc_id in in_a else "b"]

    # The same order as the pair above: shared items, then FIRST's, then SECOND's, newest first.
    rank = {"BOTH": 0, "FIRST": 1, "SECOND": 2}
    items = sorted(labels.items, key=lambda item: item.published_at, reverse=True)
    items.sort(key=lambda item: rank[where(item.doc_id)])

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

    raw = dict(zip(("a", "b"), scores(labels, scoring, decay=False)))
    adjusted = dict(zip(("a", "b"), scores(labels, scoring)))
    repeats = dict(zip(("a", "b"), redundant(labels)))
    for side in (first, other(first)):
        lines.append(
            f"{shown_as[side]}: raw_score={raw[side]:.2f} recency_adjusted={adjusted[side]:.2f} "
            f"redundant={repeats[side]}"
        )
    lines.append(f"Decision: {shown_as[scored_winner(labels, scoring)]}")
    return "\n".join(lines)


@dataclass
class ApprovalCheck(Review):
    """Not blind: you see the judge's labels and the scores they give, with a random config first."""

    name = "approval check"

    scoring: Scoring = field(kw_only=True)

    def keys(self, labels: PairLabels) -> list[tuple[str, ...]]:
        return [(labels.gsis_id,)]

    def key(self, record: ApprovalJudgment) -> tuple[str, ...]:
        return (record.gsis_id,)

    def ask(self, labels: PairLabels, key: tuple[str, ...], pair: Pair, title: str) -> ApprovalJudgment | None:
        first = self.rng.choice(["a", "b"])
        roster = "\n".join(pair.roster_lines)
        body = f"{render_pair(pair, first)}\n\n{roster}\n\n{labels_text(labels, pair, first, self.scoring)}"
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
