# Eval specs: `evals/data/specs/<name>.yaml`

One LLM-judged eval: which week, how many players to draw, and the configs to compare. Run it
with `make eval SPEC=<name>` or `python -m evals.llm_judge evals/data/specs/<name>.yaml`.

Unknown keys raise. `week` and `configs` are required; the rest have defaults.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `week` | int | required | The target week every sample uses. It needs regular-season games; players on a bye are never drawn. Choose it after checking `python -m evals.coverage --week W` for polling gaps. |
| `n` | int | `30` | How many players to draw. More than the eligible players raises. |
| `seed` | int | `0` | Seeds the draw: the same seed, week, and `min_ppg` give the same players. |
| `min_ppg` | float | `5.0` | Players averaging fewer PPR points per game before `week` are never drawn. Drawing is without replacement and weighted by the square of those points per game, so productive players come up more. Only `ACT` players on teams playing that week are eligible. |
| `recheck` | int, 0 or more | `5` | How many labeled samples the run re-labels with a fresh shuffle to measure the judge's consistency. `0` skips it. |
| `configs` | map, at least two | required | The configs to compare, below. |

## `configs`

A map of name to either a path or inline overrides. The name labels the config in the report.
**The first entry is the baseline** every other config is compared against, so order matters;
`--full` on the report compares every pair instead.

```yaml
configs:
  bm25: evals/data/configs/bm25.yaml                  # a path, relative to the repo root
  hybrid-no-recency: {news: {ranker: {bm25: 1, dense: 1}}}   # or the overrides inline
```

Each value is an [override file](config.md#override-files) or the same overrides written inline,
merged over the base config (`--config`, default `config.yaml`). A config with no overrides can
be `{}`.

## What a spec fixes, and what it doesn't

The run lives in `evals/data/runs/<spec file name>/`. The samples are drawn once, on the first
run, and kept as `samples.jsonl`, with each player's news frozen at that moment; rerunning a
spec resumes the same run.

| Edit after the run exists | Effect |
| --- | --- |
| `configs`, the contents of an override file, or the judge's rubric | The run refuses to resume; use a new spec name. |
| `week`, `n`, `seed`, `min_ppg` | **Ignored.** The samples already exist, so they aren't redrawn. Use a new spec name to draw a different set. |
| `recheck` | Takes effect on the next run. |

Before the first draw, the run warns (without stopping) if the stored news doesn't reach back
to the window's start or polls ran in under 80% of its slots.

## Example

`evals/data/specs/rankers.yaml` compares every ranker against `bm25`:

```yaml
week: 12
n: 100
seed: 0
recheck: 25
configs:
  bm25: evals/data/configs/bm25.yaml        # baseline
  dense: evals/data/configs/dense.yaml
  recency: evals/data/configs/recency.yaml
  hybrid: evals/data/configs/hybrid.yaml
  hybrid-no-recency: {news: {ranker: {bm25: 1, dense: 1}}}
```
