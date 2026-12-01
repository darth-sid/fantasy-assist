"""The report for an LLM-labeled run, recomputed from stored labels and a scoring file (no LLM calls)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from evals.llm_judge.scoring import SCORING_PATH, Scoring, load_scoring, scored_winner, scores
from evals.models import CATEGORIES, PairLabels, RunMeta
from evals.run_store import RunStore
from evals.stats import win_rate_line


def report_lines(labels: list[PairLabels], meta: RunMeta, scoring: Scoring) -> list[str]:
    """Win counts and rate, mean score per config, and how many items of each category each side retrieved."""
    judged = [record for record in labels if not record.identical]
    counts = Counter(scored_winner(record, scoring) for record in judged)
    side_scores = [scores(record, scoring) for record in judged]
    categories = {side: Counter() for side in ("a", "b")}
    for record in judged:
        category = {item.doc_id: item.category for item in record.items}
        categories["a"].update(category[doc_id] for doc_id in record.a)
        categories["b"].update(category[doc_id] for doc_id in record.b)

    lines = [
        f"Results ({len(labels)} pairs, judge {meta.judge_model}, rubric {meta.rubric_version}):",
        f"  A ({meta.a_config}): {counts['a']} wins",
        f"  B ({meta.b_config}): {counts['b']} wins",
        f"  ties: {counts['tie']}",
        f"  identical (not sent to the judge): {len(labels) - len(judged)}",
        win_rate_line(counts["a"], counts["b"]),
    ]
    if judged:
        mean_a = sum(a for a, _ in side_scores) / len(judged)
        mean_b = sum(b for _, b in side_scores) / len(judged)
        lines.append(f"  mean score over {len(judged)} labeled pairs: A {mean_a:.2f}, B {mean_b:.2f}")
    lines.append("  items retrieved by category:      A     B")
    for name in CATEGORIES:
        lines.append(f"    {name:<28}{categories['a'][name]:>6}{categories['b'][name]:>6}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.report")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument("--scoring", type=Path, default=SCORING_PATH, help="scoring file")
    args = parser.parse_args()

    store = RunStore.open(args.run)
    print("\n".join(report_lines(store.labels(), store.meta, load_scoring(args.scoring))))


if __name__ == "__main__":
    main()
