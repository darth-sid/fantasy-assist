"""Blind human check of a random subset of an LLM-judged run, to measure agreement with the judge."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from evals.llm_judge.review import Review
from evals.models import AgreementJudgment, LLMJudgment
from evals.pairs import PICK, Pair, render_pair, winner
from evals.run_store import RunStore
from evals.stats import wilson_interval
from evals.tui import ask
from ffassistant.config import CONFIG_PATH, load_config

_OUTCOMES = ("a", "b", "tie")


@dataclass
class AgreementCheck(Review):
    """You pick blind, with a random config first; the record sets your pick beside the LLM's."""

    name = "agreement check"

    def ask(self, judgment: LLMJudgment, pair: Pair, title: str) -> AgreementJudgment | None:
        first = self.rng.choice(["a", "b"])
        choice = ask(title, render_pair(pair, first), PICK, self.read_key)
        if choice == "quit":
            return None
        return AgreementJudgment(gsis_id=judgment.gsis_id, human=winner(choice, first), llm=judgment.winner)

    def load(self, store: RunStore) -> list[AgreementJudgment]:
        return store.agreements()

    def append(self, store: RunStore, record: AgreementJudgment) -> None:
        store.append_agreements([record])


def summary_lines(records: list[AgreementJudgment]) -> list[str]:
    """Agreement rate with a Wilson 95% CI, then counts of human vs LLM outcomes."""
    if not records:
        return ["No agreement judgments yet."]
    agreed = sum(r.human == r.llm for r in records)
    low, high = wilson_interval(agreed, len(records))
    pairs = Counter((r.human, r.llm) for r in records)
    lines = [
        f"Agreement: {agreed / len(records):.0%} of {len(records)} pairs "
        f"(95% CI {low:.0%} to {high:.0%}); LLM inconsistent verdicts count as tie",
        "  human \\ LLM    a    b  tie",
    ]
    for outcome in _OUTCOMES:
        cells = "".join(f"{pairs[(outcome, llm)]:>5}" for llm in _OUTCOMES)
        lines.append(f"  {outcome:<11}{cells}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.agreement")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument("-n", type=int, default=20, help="how many pairs to judge in total")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config for the news store")
    args = parser.parse_args()

    records = AgreementCheck(load_config(args.config)).run(args.run, args.n)
    print()
    print("\n".join(summary_lines(records)))


if __name__ == "__main__":
    main()
