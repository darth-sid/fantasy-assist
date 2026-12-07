# `config.yaml`

Settings for the assistant, the news collector, and news retrieval, loaded once per entry point
from `--config` (default: the repo's `config.yaml`). Every field is required, unknown keys
raise, and paths inside it are relative to the repo root.

```yaml
season: 2026                   # NFL season for rosters, schedule, stats, tagger; evals refuse samples from another season
default_scoring_format: PPR    # used when a question names none: PPR | Half-PPR | Standard
news_dir: data/news            # news.db (items, tags, embeddings) and ingest.jsonl (poll log)

llm:
  provider: anthropic          # only "anthropic" exists
  parser_model: claude-haiku-5-5   # extracts players, week, and scoring format from the question
  answer_model: claude-haiku-5-5   # writes the start/sit answer
  judge_model: claude-haiku-5-5    # eval judge; read from the base config only, recorded in a run's meta.json

ingest:
  feeds:                       # name -> RSS URL; name is the item's source and keys ingest/overrides.py
    rotowire: https://www.rotowire.com/rss/news.php?sport=NFL
    espn: https://www.espn.com/espn/rss/nfl/news

news:
  top_k: 5                     # most items in the player's own bucket (always newest first)
  team_top_k: 3                # most items in the team bucket, ordered by ranker
  opponent_top_k: 3            # most items in the opponent bucket, ordered by ranker
  lookback_days: 14            # window: published in [cutoff - this, cutoff); cutoff = min(now, kickoff)
  max_summary_chars: 500       # summaries cut to this (shown to the LLM and used for ranking)

  # recency | bm25 | dense, or a map of ranker -> weight (> 0) fused by reciprocal rank fusion.
  # Team and opponent buckets only. A typo in a string is caught when news is read; in a map, at load.
  ranker:
    bm25: 1
    dense: 1
    recency: 1
  rrf_k: 60                    # fusion constant, > 0; used only when ranker is a map; larger flattens top ranks

  # Templates use str.format: only {player}, {team}, {opponent} are allowed ({team} and {opponent}
  # fill as "Cincinnati Bengals (CIN)"). Write them in the news's own words, not position names.
  query_team: >-               # bm25, team bucket: keywords
    quarterback passing receiver receiving tight end running back rushing backfield offensive line
    injury questionable doubtful ruled out limited non-participant practice return activated
    reserve role starter snaps targets carries workload depth chart
  query_opponent: >-           # bm25, opponent bucket: keywords
    {opponent} defense defensive cornerback safety linebacker edge rusher lineman
    injury questionable doubtful ruled out limited non-participant practice return activated
    reserve sacks interception tackles
  query_team_dense: >-         # dense, team bucket: a sentence, which suits embeddings better
    Injury, practice, or role update for a {team} offensive player who affects {player}: the
    quarterback, receivers, tight end, running backs, or offensive line ruled out, limited,
    returning, or changing roles.
  query_opponent_dense: >-     # dense, opponent bucket
    Injury or availability update for a {opponent} defensive player such as a cornerback,
    safety, linebacker, or pass rusher: practice participation, questionable, ruled out, or
    returning.
  embedding_model: BAAI/bge-small-en-v1.5   # fastembed model; after changing it run ffassistant.ingest.index --rebuild
  embedding_cache_dir: .cache/fastembed     # where models download
```

## Override files

`evals/data/configs/*.yaml` hold a subset of the keys above, merged over the base config by the
eval tools (a [spec](spec.md) names them, or writes the same overrides inline). Maps merge key
by key and scalars replace, except `news.ranker`, which is replaced whole. An empty file changes
nothing, and unknown keys still raise.

```yaml
# evals/data/configs/hybrid.yaml
news:
  ranker:          # replaces the base ranker entirely, so a ranker left out is excluded
    bm25: 1
    dense: 1
    recency: 1
```
