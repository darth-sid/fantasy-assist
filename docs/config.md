# `config.yaml`

The settings for the assistant, the news collector, and news retrieval. Loaded once at each
entry point (`python -m ffassistant`, `ffassistant.ingest`, the eval tools) from `--config`,
default `config.yaml` at the repo root.

Every field is required; there are no defaults. The config is frozen once loaded. Unknown keys
raise.

## Top level

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `season` | int | `2026` | The NFL season every lookup uses: rosters, schedule, stats, depth charts, and the tagger's gazetteer. Pinned rather than read from the calendar. Eval samples carry their season, and an eval refuses to run if a config's `season` differs from its samples'. |
| `default_scoring_format` | string | `PPR` | The format used when a question doesn't state one. Must be `PPR`, `Half-PPR`, or `Standard`; it's checked when a request is validated, so a bad value fails every question that doesn't name a format. |
| `news_dir` | path | `data/news` | Where the collector writes and the assistant reads: `news.db` (items, tags, embeddings), `ingest.jsonl` (the poll log), and a legacy `items.jsonl` that `ffassistant.ingest.migrate` imports. Relative to the repo root; created on first use. |

## `llm`

Which provider and models the LLM touch points use. Models are API model ids. Don't add
sampling parameters; there are none in the config because current Claude models reject them.

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `provider` | string | `anthropic` | Which `LLMClient` to build. Only `anthropic` exists; anything else raises `unknown LLM provider` when the first client is created. |
| `parser_model` | string | `claude-haiku-5-5` | Extraction: maps the question's player mentions to ids, and reads week and scoring format. |
| `answer_model` | string | `claude-haiku-5-5` | The start/sit answer. |
| `judge_model` | string | `claude-haiku-5-5` | The eval judge that labels news items. Read from the *base* config only, so an eval's override files can't change it; it's recorded in the run's `meta.json`. |

## `ingest`

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `feeds` | map of name to URL | `rotowire`, `espn` | The RSS feeds one `python -m ffassistant.ingest` poll fetches. The name is the item's `source`, appears in the poll log, and keys the per-feed overrides in `ffassistant/ingest/overrides.py` (date parsing, id keys), which are code, not config. Each feed is fetched independently; one failing doesn't stop the rest. Removing a feed keeps its stored items. See CLAUDE.md for what to check before adding one. |

## `news`

News retrieval: how much to show, over what window, ranked how. Everything here applies when
the answer (or an eval) reads news; the collector only uses `embedding_model` and
`embedding_cache_dir`.

### Buckets and window

News comes in three buckets, and an item lands in the first it qualifies for: the player's own,
their team's, then the opponent's.

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `top_k` | int | `5` | Most items in the player's own bucket. Always newest first, whatever `ranker` says. |
| `team_top_k` | int | `3` | Most items in the team bucket, ranked by `ranker`. |
| `opponent_top_k` | int | `3` | Most items in the opponent bucket, ranked by `ranker`. |
| `lookback_days` | int | `14` | The window: items published at or after `cutoff - lookback_days` and before the cutoff. The cutoff is the earlier of now and the target week's kickoff. Also the default `--days` of `evals.coverage` and the window an eval-week coverage warning checks. |
| `max_summary_chars` | int | `500` | Summaries are stripped of boilerplate, then cut to this many characters (with `...`). It applies to what the answer sees and to the text the rankers index, so it changes ranking too. |

### Ranking

Applies to the team and opponent buckets only.

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `ranker` | string, or map of ranker to weight | `{bm25: 1, dense: 1, recency: 1}` | A single ranker, or a fusion of several. |
| `rrf_k` | int, greater than 0 | `60` | The reciprocal-rank-fusion constant, used only when `ranker` is a map: each ranker contributes `weight / (rrf_k + rank)`. Larger values flatten the gap between top ranks. Ignored when `ranker` is a string. |

`ranker` forms:

- `recency`: newest first.
- `bm25`: keyword match against the query templates (stemmed, over every tagged item in the window).
- `dense`: embedding similarity (`embedding_model`) against the dense templates.
- A map such as `{bm25: 1, dense: 1}` fuses the named rankers. Keys are limited to `bm25`,
  `dense`, and `recency`, weights must be above 0, and at least one must be listed. Leave a
  ranker out to exclude it.

A misspelled single-ranker string isn't caught at load; the news source fails with
`unknown news ranker` when news is read. A misspelled key in a map is caught at load.

### Query templates

What each ranker looks for. A template is filled with `str.format`, so the only placeholders
are `{player}`, `{team}`, and `{opponent}`; any other brace makes the news source fail, and the answer says news failed to load. `{team}`
and `{opponent}` fill as the full name and abbreviation (`Cincinnati Bengals (CIN)`), since news
says "Bengals" or "Cincinnati" and rarely the abbreviation. Use the news's own words (practice
participation, status terms): RotoWire almost never names a position.

| Field | Used by | Bucket | Meaning |
| --- | --- | --- | --- |
| `query_team` | `bm25` | team | Keywords for news about the player's team that affects the player. Lists every offensive position, since any of them changes a player's outlook. |
| `query_opponent` | `bm25` | opponent | Keywords for the opposing defense's availability. |
| `query_team_dense` | `dense` | team | The same intent as a sentence, which suits embeddings better. |
| `query_opponent_dense` | `dense` | opponent | The opponent version of the above. |

A fused ranker uses each part's own templates, so all four matter for the default config. A
single-ranker config only needs the pair its ranker uses, but all four must still be present.
`recency` ignores templates.

### Embeddings

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `embedding_model` | string | `BAAI/bge-small-en-v1.5` | The [fastembed](https://github.com/qdrant/fastembed) model used to embed items at index time and queries at answer time. Vectors are stored per model, so switching keeps the old ones, but items must be embedded with the new model before `dense` or a fusion that includes it can rank them. Run `python -m ffassistant.ingest.index --rebuild` after changing it. |
| `embedding_cache_dir` | path | `.cache/fastembed` | Where downloaded models are cached. Relative to the repo root, gitignored. The model loads only when a ranker or the indexer needs it, so a config without `dense` never loads it. |

## Override files

A file with a subset of this config's keys, merged over a base config. Evals use them to vary
one setting per config: `evals/data/configs/*.yaml` hold the rankers, and a [spec](spec.md)
names them (or writes the same overrides inline). `evals.compare` takes two with `-a` and `-b`.

```yaml
# evals/data/configs/bm25.yaml
news:
  ranker: bm25
```

Merge rules (`load_config`):

- Overrides apply in order, each over the result of the last, then the whole thing is validated
  like any config. An unknown key raises, even in an override.
- Maps merge key by key; scalars replace.
- `news.ranker` is the exception: it's replaced whole. An override of `{bm25: 1, dense: 1}`
  drops `recency` rather than keeping it from the base.
- An empty file is an override that changes nothing.

Evals only run news retrieval, so `news` is the section worth overriding. `season` must still
match the samples, and `llm.judge_model` always comes from the base config.
