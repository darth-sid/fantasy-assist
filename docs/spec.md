# Eval specs: `evals/data/specs/<name>.yaml`

One LLM-judged eval: which week, how many players to draw, and the configs to compare. Run it
with `make eval SPEC=<name>`; its run lives in `evals/data/runs/<name>/`. Unknown keys raise;
`week` and `configs` are required.

```yaml
week: 12             # required. Target week for every sample; needs regular-season games (check evals.coverage first)
n: 100               # default 30. Players to draw; more than the eligible raises
seed: 0              # default 0. Same seed, week, and min_ppg give the same players
min_ppg: 5.0         # default 5.0. Never draw a player averaging fewer PPR points per game before the week.
                     # Draws are weighted by that average squared, from ACT players on teams playing
recheck: 25          # default 5, 0 or more. Labeled samples re-labeled to measure judge consistency; 0 skips it

configs:             # required, at least two. name -> override file or inline overrides
  bm25: evals/data/configs/bm25.yaml   # the FIRST entry is the baseline the others are compared with
  dense: evals/data/configs/dense.yaml # a path is relative to the repo root
  hybrid-no-recency: {news: {ranker: {bm25: 1, dense: 1}}}   # or the overrides inline ({} for none)
```

The samples are drawn once, on the first run, and kept in the run directory. Editing `week`,
`n`, `seed`, or `min_ppg` afterwards has no effect (use a new spec name); editing `configs`, an
override file, or the judge's rubric makes the run refuse to resume; `recheck` can change freely.
