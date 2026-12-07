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
from evals.core.stats import holm_adjust, sign_test, win_rate_line


def _outcomes(labels: list[SampleLabels], name: str, baseline: str, scoring: Scoring) -> Counter[str]:
    """Winner counts (config names and "tie") over the samples where the two configs' lists differ."""
    differ = [record for record in labels if record.lists[name] != record.lists[baseline]]
    return Counter(scored_winner(record, name, baseline, scoring) for record in differ)


def _versus_lines(
    labels: list[SampleLabels], name: str, baseline: str, outcomes: Counter[str], adjusted: float
) -> list[str]:
    identical = sum(record.lists[name] == record.lists[baseline] for record in labels)
    return [
        f"  {name} vs {baseline}: {outcomes[name]} wins, {outcomes[baseline]} losses, "
        f"{outcomes['tie']} ties, {identical} identical",
        "  " + win_rate_line(outcomes[name], outcomes[baseline], name, adjusted),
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


def provenance_lines(meta: RunMeta) -> list[str]:
    """The commit the run was created at, and a warning if the working tree had uncommitted changes."""
    if meta.commit is None:
        return ["  commit unknown"]
    if not meta.dirty:
        return [f"  commit {meta.commit[:12]}"]
    return [
        f"  commit {meta.commit[:12]} + uncommitted changes",
        "  WARNING: the working tree had uncommitted changes when this run was created, "
        "so the commit alone doesn't reproduce it",
    ]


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
        *provenance_lines(meta),
    ]
    pairs = list(combinations(names, 2)) if full else [(baseline, name) for name in names[1:]]
    outcomes = [_outcomes(labels, second, first, scoring) for first, second in pairs]
    adjusted = holm_adjust(
        [sign_test(counts[second], counts[first]) for (first, second), counts in zip(pairs, outcomes)]
    )
    for (first, second), counts, p in zip(pairs, outcomes, adjusted):
        lines += _versus_lines(labels, second, first, counts, p)
    lines.append(f"  p-values are Holm-adjusted across {len(pairs)} comparison{'s' * (len(pairs) != 1)}")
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


def sensitivity_lines(labels: list[SampleLabels], meta: RunMeta, scorings: dict[str, Scoring]) -> list[str]:
    """Each config but the baseline under every scoring file: its win rate against the baseline
    excluding ties, and its mean score over the labeled samples."""
    names = list(meta.configs)
    baseline = names[0]
    judged = [record for record in labels if not record.identical]
    cells: dict[str, dict[str, str]] = {name: {} for name in names[1:]}
    for column, scoring in scorings.items():
        for name in names[1:]:
            counts = _outcomes(labels, name, baseline, scoring)
            decisive = counts[name] + counts[baseline]
            rate = f"{counts[name] / decisive:.0%} of {decisive}" if decisive else "no decisive"
            mean = statistics.fmean(scores(record, scoring)[name] for record in judged) if judged else float("nan")
            cells[name][column] = f"{rate}, mean {mean:.2f}"
    label_width = max(len(name) for name in names[1:])
    widths = {column: max(len(column), *(len(row[column]) for row in cells.values())) for column in scorings}
    lines = [f"Sensitivity to scoring (win rate against {baseline} excluding ties, mean score):"]
    lines.append("  " + " " * label_width + "".join(f"  {column:<{widths[column]}}" for column in scorings))
    for name, row in cells.items():
        lines.append(f"  {name:<{label_width}}" + "".join(f"  {row[column]:<{widths[column]}}" for column in scorings))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge.report")
    parser.add_argument("run", type=Path, help="run directory from evals.llm_judge")
    parser.add_argument(
        "--scoring", type=Path, action="append",
        help="scoring file (default: evals/data/scoring.yaml); repeat it to add a sensitivity table, "
        "with the report itself from the first",
    )
    parser.add_argument("--full", action="store_true", help="every pair of configs, not just each against the first")
    args = parser.parse_args()

    store = RunStore.open(args.run)
    paths = args.scoring or [SCORING_PATH]
    scorings = {path.name: load_scoring(path) for path in paths}
    labels = store.labels()
    lines = report_lines(labels, store.meta, scorings[paths[0].name], args.full)
    if len(paths) > 1:
        lines += ["", *sensitivity_lines(labels, store.meta, scorings)]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
