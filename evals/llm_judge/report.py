"""The report for an LLM-labeled run, recomputed from stored labels and a scoring file (no LLM calls)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from evals.llm_judge.scoring import SCORING_PATH, Scoring, load_scoring, scored_winner, scores
from evals.models import CATEGORIES, RunMeta, SampleLabels
from evals.run_store import RunStore
from evals.stats import win_rate_line


def _versus_lines(labels: list[SampleLabels], name: str, baseline: str, scoring: Scoring) -> list[str]:
    differ = [record for record in labels if record.lists[name] != record.lists[baseline]]
    outcomes = Counter(scored_winner(record, name, baseline, scoring) for record in differ)
    return [
        f"  {name} vs {baseline}: {outcomes[name]} wins, {outcomes[baseline]} losses, "
        f"{outcomes['tie']} ties, {len(labels) - len(differ)} identical",
        "  " + win_rate_line(outcomes[name], outcomes[baseline], name),
    ]


def report_lines(labels: list[SampleLabels], meta: RunMeta, scoring: Scoring) -> list[str]:
    """Each config against the baseline (the first), mean score per config, and how many items of each
    category each config retrieved."""
    names = list(meta.configs)
    baseline = names[0]
    judged = [record for record in labels if not record.identical]
    lines = [
        f"Results ({len(labels)} samples, judge {meta.judge_model}, rubric {meta.rubric_version}, "
        f"baseline {baseline}):",
        f"  identical across every config (not sent to the judge): {len(labels) - len(judged)}",
    ]
    for name in names[1:]:
        lines += _versus_lines(labels, name, baseline, scoring)
    if judged:
        per_sample = [scores(record, scoring) for record in judged]
        means = ", ".join(f"{name} {sum(s[name] for s in per_sample) / len(judged):.2f}" for name in names)
        lines.append(f"  mean score over {len(judged)} labeled samples: {means}")

    categories = {name: Counter() for name in names}
    for record in judged:
        category = {item.doc_id: item.category for item in record.items}
        for name in names:
            categories[name].update(category[doc_id] for doc_id in record.lists[name])
    width = max(len(name) for name in names) + 2
    lines.append("  items retrieved by category:" + " " * 2 + "".join(f"{name:>{width}}" for name in names))
    for category in CATEGORIES:
        lines.append(f"    {category:<28}" + "".join(f"{categories[name][category]:>{width}}" for name in names))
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
