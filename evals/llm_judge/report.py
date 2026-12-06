"""The report for an LLM-labeled run, recomputed from stored labels and a scoring file (no LLM calls)."""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path

from evals.llm_judge.scoring import SCORING_PATH, Scoring, load_scoring, scored_winner, scores
from evals.core.models import CATEGORIES, RunMeta, SampleLabels
from evals.core.run_store import RunStore
from evals.core.stats import win_rate_line


def _versus_lines(labels: list[SampleLabels], name: str, baseline: str, scoring: Scoring) -> list[str]:
    differ = [record for record in labels if record.lists[name] != record.lists[baseline]]
    outcomes = Counter(scored_winner(record, name, baseline, scoring) for record in differ)
    return [
        f"  {name} vs {baseline}: {outcomes[name]} wins, {outcomes[baseline]} losses, "
        f"{outcomes['tie']} ties, {len(labels) - len(differ)} identical",
        "  " + win_rate_line(outcomes[name], outcomes[baseline], name),
    ]


def _distribution_lines(judged: list[SampleLabels], names: list[str], scoring: Scoring) -> list[str]:
    per_sample = [scores(record, scoring) for record in judged]
    width = max(len(name) for name in names)
    lines = [f"  score over {len(judged)} labeled samples (mean, median, middle half, range):"]
    for name in names:
        values = sorted(sample[name] for sample in per_sample)
        low, _, high = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else (values[0],) * 3
        lines.append(
            f"    {name:<{width}}  mean {statistics.fmean(values):6.2f}  median {statistics.median(values):6.2f}  "
            f"middle {low:.2f} to {high:.2f}  range {values[0]:.2f} to {values[-1]:.2f}"
        )
    return lines


def report_lines(labels: list[SampleLabels], meta: RunMeta, scoring: Scoring, full: bool = False) -> list[str]:
    """Each config against the baseline (the first), or with full every pair of configs; each config's
    score distribution; and how many items of each category each config retrieved."""
    names = list(meta.configs)
    baseline = names[0]
    judged = [record for record in labels if not record.identical]
    lines = [
        f"Results ({len(labels)} samples, judge {meta.judge_model}, rubric {meta.rubric_version}, "
        f"baseline {baseline}):",
        f"  identical across every config (not sent to the judge): {len(labels) - len(judged)}",
    ]
    pairs = list(combinations(names, 2)) if full else [(baseline, name) for name in names[1:]]
    for first, second in pairs:
        lines += _versus_lines(labels, second, first, scoring)
    if len(pairs) > 3:
        lines.append(f"  {len(pairs)} comparisons: expect about 1 in 20 to show p < 0.05 by chance alone")
    if judged:
        lines += _distribution_lines(judged, names, scoring)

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
    parser.add_argument("--full", action="store_true", help="every pair of configs, not just each against the first")
    args = parser.parse_args()

    store = RunStore.open(args.run)
    print("\n".join(report_lines(store.labels(), store.meta, load_scoring(args.scoring), args.full)))


if __name__ == "__main__":
    main()
