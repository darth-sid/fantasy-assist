# Configuration reference

Every field of the files that configure the assistant and its evals. Each page lists the
field's type, whether it's required, what reads it, and what changing it does. For how to
run things, see the [README](../README.md); for how the code is organized, [CLAUDE.md](../CLAUDE.md).

| File | What it configures | Reference |
| --- | --- | --- |
| `config.yaml` | The assistant, the news collector, and retrieval | [config.md](config.md) |
| Override files (`evals/data/configs/*.yaml`) | A partial `config.yaml` merged over the base, for evals | [config.md](config.md#override-files) |
| `evals/data/specs/<name>.yaml` | One LLM-judged eval: week, draw, and the configs to compare | [spec.md](spec.md) |
| `evals/data/scoring.yaml` | How the judge's labels become a score | [scoring.md](scoring.md) |
| `.env` | API credentials | [below](#env) |

## How they fit together

```
config.yaml ──────────────┐
                          ├─ merged ─> one Config per eval config ─> retrieval ─┐
override file / inline ───┘                                                     ├─> labels ─> report
                                                                                │      ^
spec.yaml  (week, n, seed, min_ppg, recheck, configs) ─> samples, run directory ┘      │
scoring.yaml ───────────────────────────────────────────────────────────────────────────┘
```

- **Base config.** Every command takes `--config path` (relative to the current directory) and
  defaults to the repo's `config.yaml`. Paths *inside* a config (`news_dir`,
  `news.embedding_cache_dir`) are relative to the repo root, so cron and launchd find the same
  files from anywhere.
- **Strict loading.** A config (the base with its overrides merged in) rejects unknown keys and
  missing ones, a spec rejects unknown keys and a missing `week` or `configs`, and `scoring.yaml`
  rejects unknown and missing keys. A typo fails at load with a message naming the key, instead
  of being ignored.
- **A run is tied to what it compares.** A spec's run directory refuses to resume if its configs,
  samples, judge model, or rubric changed. Scoring files aren't part of that: rescoring a run
  with a different `scoring.yaml` needs no new run and no LLM calls.

## `.env`

An optional file at the repo root, loaded by `python -m ffassistant` and `python -m
evals.llm_judge`. It holds credentials, not settings, and is gitignored.

| Variable | Used for |
| --- | --- |
| `ANTHROPIC_API_KEY` | Every LLM call (extract, answer, judge). Without it, an `ant auth login` profile is used. |

## Written by the tools, not configured

These live in `evals/data/runs/<name>/` (gitignored) and in `news_dir` (`data/news/`); don't
edit them by hand. The eval run files are `meta.json` (what the run compares, plus the git
commit and whether the tree was dirty), `samples.jsonl`, `labels.jsonl`, `agreement.jsonl`,
`approval.jsonl`, and `batch_id` while a provider batch is in flight. News is in `news.db`, and
`ingest.jsonl` has one record per poll.
