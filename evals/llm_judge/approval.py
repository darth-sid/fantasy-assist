"""Human approval of the LLM judge's reasoning: see a pair, its pick and reason, say if it's acceptable."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from evals.llm_judge.judge import is_inconsistent
from evals.llm_judge.review import Review
from evals.models import ApprovalJudgment, LLMJudgment, OrderVerdict
from evals.pairs import Pair, render_pair
from evals.run_store import RunStore
from evals.stats import wilson_interval
from evals.tui import Prompt, ask
from ffassistant.config import CONFIG_PATH, load_config

APPROVE = Prompt(keys={"y": "yes", "n": "no", "q": "quit"}, help="y acceptable   n not acceptable   q quit")

# Shown with A first, so an outcome reads as the displayed list it picked.
_SHOWN_AS = {"a": "FIRST", "b": "SECOND", "tie": "tie"}


def _verdict_line(heading: str, winner: str, reason: str) -> str:
    return f"{heading}: picked {_SHOWN_AS[winner]}\n  {reason}"


def verdict_text(judgment: LLMJudgment) -> str:
    """The judge's pick and reasoning in the displayed (A first) order; both orders when inconsistent."""
    if not is_inconsistent(judgment):
        return _verdict_line("Judge", judgment.winner, judgment.reason)
    orders: list[tuple[str, OrderVerdict]] = [
        ("Judge, seeing the lists in this order", judgment.a_first),
        ("Judge, seeing the lists swapped (its FIRST/SECOND are reversed)", judgment.b_first),
    ]
    lines = ["Judge was inconsistent across the two orders:"]
    lines += [_verdict_line(heading, order.winner, order.reason) for heading, order in orders]
    return "\n".join(lines)


@dataclass
class ApprovalCheck(Review):
    """Not blind: you see the judge's pick and reason and say whether they're acceptable."""

    name = "approval check"

    def ask(self, judgment: LLMJudgment, pair: Pair, title: str) -> ApprovalJudgment | None:
        body = f"{render_pair(pair, 'a')}\n\n{verdict_text(judgment)}"
        answer = ask(title, body, APPROVE, self.read_key)
        if answer == "quit":
            return None
        return ApprovalJudgment(gsis_id=judgment.gsis_id, approved=answer == "yes")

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
        f"Approved: {approved / len(records):.0%} of {len(records)} verdicts "
        f"(95% CI {low:.0%} to {high:.0%})"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.approval")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument("-n", type=int, default=20, help="how many verdicts to review in total")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="config for the news store")
    args = parser.parse_args()

    records = ApprovalCheck(load_config(args.config)).run(args.run, args.n)
    print()
    print("\n".join(summary_lines(records)))


if __name__ == "__main__":
    main()
