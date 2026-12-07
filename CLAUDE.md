# Fantasy Football Start/Sit RAG Assistant

Answers natural-language start/sit questions: resolves the players, gathers stats, schedule,
matchup, injuries, roster context, and collected news for each, and has an LLM make the call,
citing the news it used. A personal project; [README.md](README.md) is the usage guide.

**Stack:** Python 3.12+ (developed on 3.14); nflreadpy (Polars) for NFL data; Anthropic SDK
behind a provider-neutral client; feedparser + SQLite for news; bm25s + PyStemmer and fastembed
(local, numpy) for ranking; Pydantic + PyYAML for config and records; pytest.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pytest                                                  # offline; no network, no real embedding model
python -m ffassistant [--config path] [--debug] "Lamb or Jefferson?"
python -m ffassistant.ingest [--config path]            # one poll of every feed, then exit
python -m ffassistant.ingest.index [--rebuild]          # tag + embed catch-up; --rebuild redoes all
python -m ffassistant.ingest.migrate                    # one-off: old items.jsonl -> news.db
python -m evals.coverage [--week W] [--days N]          # which polls ran in a week's news window
python -m evals.generate --week W [-n 30] -o samples.jsonl      # samples for compare
python -m evals.compare samples.jsonl -a A.yaml -b B.yaml -o evals/data/runs/<name>
make eval SPEC=<name> [SYNC=1] [FULL=1]                          # LLM eval of evals/data/specs/<name>.yaml
make report SPEC=<name> [SCORING=path] [FULL=1]         # rescore stored labels, no LLM calls
make agreement SPEC=<name> / make approval SPEC=<name>  # hand checks (interactive, CHECK_N=20)
```

- LLM commands need `ANTHROPIC_API_KEY` (`.env` at the repo root is loaded) or an
  `ant auth login` profile.
- Ingest is scheduled externally every 15 minutes (cron or launchd; README has both).
  Schedulers send stdout to `/dev/null` (point it at a file to keep readable lines) and
  stderr to `data/ingest.err`.
- No linter or formatter is configured.

## Architecture

All code is in the `ffassistant/` package (absolute imports, `from ffassistant.x import ...`),
three stages plus shared plumbing; `evals/` sits beside it. `tests/` mirrors both.

**Dependency rules.** `resolution/` never imports `answering/`. `answering/` may import
`resolution.models`, `ingest.store.NewsStore` (reads only), and `ingest.models`. `ingest/`
imports nothing from `resolution/` or `answering/`. `evals/` may import anything in
`ffassistant`; `ffassistant` never imports `evals`. Each type lives in the stage that owns
it (no shared contracts module).

**Plumbing.**
- `config.py` + `config.yaml`: frozen Pydantic `Config` (`season`, `default_scoring_format`,
  `news_dir`, sections `llm`, `ingest`, `news`); unknown or missing keys raise.
  `load_config(path, overrides)` deep-merges override files or inline dicts in order
  (a `news.ranker` dict is replaced whole). Paths (`news_dir`, `news.embedding_cache_dir`)
  resolve against the repo root.
- `clients/`: all raw external access. `nflreadpy_client.py` (loaders, `get_current_week()`),
  `rss_client.py` (`fetch_feed`), `embedding_client.py` (`get_embedder`, fastembed loaded on
  first use; `documents` embeds passages, `query` adds the model's retrieval prefix), `llm_client.py` (the `LLMClient` ABC: `query`, `query_many`, `query_batch`,
  with `QueryRequest`, `SystemBlock`, `TokenUsage`, `StructuredResponse`, `QueryError`;
  `get_llm_client(cfg.llm)`), `anthropic_client.py` (the only SDK user; Message Batches for
  `query_batch`, resumable via a job file holding the batch id and a request fingerprint,
  deleted once results are in). `query` raises when the reply has no parsed output (e.g. cut
  off at `max_tokens`); `query_many` / `query_batch` return results in request order with
  failures as `QueryError` instead of raising. Nothing else imports nflreadpy, requests,
  fastembed, or the SDK.
- `__main__.py`: orchestration only: request -> `extract` -> `validate` -> `answer`, printing
  the answer and a `Sources:` block; on `RequestValidationError` it prints each error and
  exits 1 without answering. `--debug` prints the extracted request and its cache tokens,
  validation's rejected mentions, the `--- News ranking ---` block, and the full answer
  context, and sends the `ffassistant` logger (rankers' query text, hybrid's per-part ranks)
  to stdout without other libraries' debug output.

**Stage 0, `ingest/`** (`python -m ffassistant.ingest`): builds the news history.
- `poll.py`: fetches each feed independently (one failing doesn't stop others), parses with
  feedparser into `NewsItem`s, `store.add_items` (repeats, within a poll or across polls,
  are ignored by the primary key), then runs the index catch-up, prints a readable status,
  and appends a `PollRecord` to `data/news/ingest.jsonl` (`poll_log.py`). Entries without a
  link are skipped; a malformed feed that still has entries is used with a warning. An index
  failure leaves the items for the next catch-up. Exit 1 only if every feed failed.
- `models.py`: `NewsItem` (`url` stripped of whitespace and `#fragment` only; `published_at`
  falls back to `fetched_at` when the feed's date is missing or unparseable; `body` = the
  summary without RotoWire's trailing boilerplate, shared by ingest and answering),
  `NewsTags` (`position_text`: tagged positions -> words), and the poll record types.
- `overrides.py`: per-feed `DATE_PARSERS` and `ID_KEYS` registries. Adding a feed: fetch it
  and check item count, date span, description quality, link uniqueness, and whether
  feedparser parses its dates; register an override only for what fails, and record the
  findings in API_CONTEXT.md.
- `store.py`: `NewsStore`, the only access to `data/news/news.db` (SQLite in WAL mode, so a
  poll can write while an answer reads): `items` (append-only, `doc_id` key), `tags`
  (`player` / `team` / `position` rows, rebuildable; `replace_tags` swaps them in one
  transaction, so a failed rebuild keeps the old ones), `embeddings` (`(doc_id, model)` key,
  so a model change keeps the old vectors). General filters (`items(player=, team=, tagged=,
  published_from=, published_before=, fetched_before=, unembedded=)`) rather than per-caller
  methods.
- `gazetteer.py` + `tag.py`: deterministic tagger: roster name keys and team aliases ->
  player, team, and position tags. Teams come from the season's rosters only, since
  `load_teams` also lists relocated franchises and a duplicate Rams row. Aliases are the team
  name, nickname, and unique city; abbreviations never are. Names match whole words, longest
  first, non-overlapping, so `Parker Washington` is a player and not the `WAS` city alias.
  `name_key` lowercases, straightens quotes, drops periods and a trailing `jr` / `sr` /
  `ii` / `iii` / `iv`.
- `index.py`: catch-up (tag untagged, embed unembedded) or `--rebuild`. Tags are saved before
  embedding starts, since the embedded text (`embedding_text(item, tags)`: title, body,
  position terms) uses them; the model loads only when something needs embedding.

**Stage 1, `resolution/`**: prompt -> `ValidatedRequest`.
- `extract.py`: LLM (`llm.parser_model`) maps mentions to `gsis_id`s with the season's
  fantasy roster (`roster.py`, QB/RB/WR/TE/K, every status, ~21k tokens) in a prompt-cached
  system block, plus week (relative weeks resolved from the current week; a stated week
  returned as written, even if invalid) and scoring format (common phrasings normalized).
- `validate.py`: deterministic checks. Request-level errors (no players, week outside 1-18,
  format not `PPR` / `Half-PPR` / `Standard`, every mention rejected) raise
  `RequestValidationError` together. Unresolved or unknown ids go to `rejected` and the rest
  are still answered; a repeated id is dropped silently. Defaults: the current week and
  `default_scoring_format`.

**Stage 2, `answering/`**: `ValidatedRequest` -> `Answer`.
- `generate.py`: `answer()` = `gather_inputs` (per player, `player_context` + every
  source) -> `context.render_context` -> LLM (`llm.answer_model`) -> `Answer(answer,
  citations)`; cited ids not in the context are dropped.
- `player_context.py`: team and roster status come from the player's latest roster row at
  or before the target week.
- `sources/`: one module per source, each returning `SourceResult[T]` (`status` ok / empty
  / error plus its own rich data type):
  - `recent_stats` and `defense` (points allowed per game to the position) use REG games
    strictly before the target week.
  - `schedule`: weeks 1..target, kickoff from `gameday` + `gametime` read as Eastern
    (midnight when the time is null); also `kickoff`, `target_week`, `news_cutoff`.
  - `injuries`: `empty` = no report for the team that week (not out yet, or bye); `ok` with
    no entry = the team reported and the player isn't on it.
  - `team_context`: the player's offense starters (QB1, RB1-2, WR1-3 ranked across all
    receivers, TE1, the line; the player left out, their slot kept) and the opponent's base
    defense plus nickel back, from the last depth chart before the news cutoff, with usage
    (`summarize`) and this week's designation. Snap shares come from `snaps`.
  - `news`: the window `cutoff - news.lookback_days <= published_at < cutoff` (plus
    `fetched_before`, which only evals set); player, team, and opponent buckets from the
    tags, an item in the first it qualifies for; untagged items match none. Summaries are
    stripped of boilerplate and cut to `news.max_summary_chars`; buckets render newest
    first.
- `ranking/`: `Ranker` ABC (`score(query, candidates)`; base `top_k` orders and caps) with
  `RecencyRanker`, `BM25Ranker`, `DenseRanker`, and `HybridRanker` (weighted reciprocal rank
  fusion of the others). A `Query` holds the bucket, player, and team labels; each ranker
  fills its own templates from `NewsConfig`. `news()` builds one ranker per request. Ties go
  to the newer item. BM25 drops zero scores (a bucket can come up short); dense has no cutoff
  (buckets fill to their cap); hybrid leaves out a candidate no part scored. Only the rankers
  a config names are built, so a config without `dense` never loads the embedding model.
- `context.py`: renders everything as text; every failure or absence is an explicit line,
  so a player never silently disappears. Per player: an `Interpreted "<mention>" as ...`
  line when the mention differs from the roster name, roster status (non-`ACT`), injury
  line, target week, the matchup line (rank among defenses, league average) with a fixed
  small-sample / not-opponent-adjusted caveat, roster context, news, then a season summary
  and one line per past week. Points show only in the request's format (Half-PPR derived).
  `render_team_context` is shared with evals.

**Evals, `evals/`** (offline): commands at the top (`generate`, `compare`, `coverage`, the
`llm_judge/` package), shared modules in `evals/core/` (`models`, `pairs`, `run_store`,
`spec`, `stats`, `tui`, `cli`, `provenance`, `news_window`), and data in `evals/data/` (`configs/` override files,
`specs/`, `scoring.yaml`, gitignored `runs/`). No tool imports another.
- A spec (`evals/data/specs/<name>.yaml`) names a week, draw, recheck count, and configs
  (override files or inline overrides; the first is the baseline). Its run is
  `evals/data/runs/<name>/`: `meta.json` (`RunMeta`: the configs' override data, samples
  path, judge model from the base config's `llm.judge_model`, and `rubric_version`, a hash
  of the rubric and categories, plus the git `commit` and whether the tree was `dirty` when the
  run was created, which the report prints), `samples.jsonl` (drawn once), `labels.jsonl`, plus
  `agreement.jsonl` / `approval.jsonl` from the hand checks. `run_store.py` owns every path;
  `tui.py` (key prompts) knows nothing about judging.
- `compare.py`: blind human A/B of two override configs, one pick per sample with the arrow
  keys; which config shows first is random, and identical lists are recorded as a tie
  without asking.
- `generate.py`: draws `ACT` players on teams playing that week, weighted by the square of
  their PPR points per game before it, never below `min_ppg`, without replacement; same seed,
  same players. Before samples are written (`generate`, and a spec run's first draw), it warns
  if the week's news window starts before the earliest `fetched_at` in the store, or if polls
  ran in under 80% of the window's 15-minute slots (`news_window.py`, which also holds
  `week_window` and the slot count, shared with `coverage`); it never refuses.
- `pairs.py` is what every judge sees: `retrieve` runs each config's news for a sample
  (frozen at its `as_of`), flattened into one list per config; it returns None (sample
  skipped, retried on rerun) on a bye, no schedule, or a news error. `render_lists` shows
  items every list has once, then each list's own (compare, approval); `render_items` is the
  LLM judge's view (header, roster context, numbered items, no dates or list markers).
- `llm_judge/`:
  - `judge.py` labels every item in the union of the configs' lists (one call per player;
    a sample whose lists are all identical is recorded without one). Items are shuffled with
    `Random(gsis_id)`, so a rerun sends the same requests and can resume a batch. The rubric
    asks for the first of five categories that applies (`player_role`, `own_offense`,
    `opponent_defense`, `game_context`, `unrelated`), `same_as` (the same news from another
    outlet or wording; a later update on the same subject isn't), and a reason, and says to
    judge who matters from the starters block, not memory. `recheck` re-labels a few
    samples with a fresh shuffle (its batch isn't resumable) and reports category agreement,
    grouping agreement over every item pair, and link agreement: of the pairs grouped
    together in either labeling, the share grouped in both.
  - `scoring.py`: per list, weight x 0.5 ^ (age / half-life) for positive weights (negative
    ones don't decay), the best item per `same_as` group (resolved transitively), plus
    `redundancy_penalty` per repeat; full lists are scored, so shared items cancel; a tie is
    within `tie_margin`.
  - `report.py`: each config against the baseline (or every pair), win rates with a Wilson
    interval, exact sign test, and Holm-adjusted p-values across the report's comparisons
    (`core/stats.py`, stdlib only), score distributions, and category counts per config. A
    repeated `--scoring` adds a table of each config's win rate and mean score per scoring file.
  - `agreement.py` (blind, per item, drawn only from items some list lacks; `-n` draws at
    random, `--per-category N` draws N per judge category, all of a rarer one, and the summary
    adds agreement per judge category) and
    `approval.py` (per player, every list with labels and scores) are the hand checks on
    the judge, sharing `review.py`: units are rebuilt from recorded doc_ids (skipped if an
    item is gone), and `--config` supplies only `news_dir` and `max_summary_chars`.
- `coverage.py`: day x 15-minute-slot grid of `ingest.jsonl` over a week's news window.

**LLM touch points.** Two in the app (extract, answer) and the judge in evals; prompts and
output schemas live in the modules that use them. Models are `claude-haiku-5-5` (config).
The answer's system prompt tells it to:
- say plainly when a player's data is missing or failed to load rather than fill the gap;
- treat a bye as no points, `Out` / reserve / PUP as not playing, `Doubtful` as unlikely,
  `Questionable` as uncertain;
- not let the matchup rank outweigh the player's own usage and production;
- mention unresolved players and any name interpretation it relied on;
- treat news as the most current word on availability and role, cite each item it relies
  on by id, and flag news that conflicts with the injury report, favoring the more recent;
- treat team and opponent news as context that shouldn't outweigh the player's own;
- trust the starter blocks (this season) over its memory of a player's reputation.

## Style & conventions

- Short docstrings: utility modules and public API get one line, two at most. If a function
  seems to need more, ask the user rather than writing it.
- Config is loaded once per entry point (each takes `--config path`) and passed down; nothing
  reads config from a global. Entry points and stage functions take the whole `Config`;
  helpers take the narrowest piece (`cfg.llm`, `news_dir`, `cfg.news`). Variants are
  `model_copy(update=...)` copies.
- Constants that aren't tuning knobs stay in code, not config.
- Composable, explicit designs: no hidden state, no closures (lift nested functions to module
  level); pick OO or functional per case so callers stay simple.
- Timestamps are ISO 8601 UTC strings (they sort correctly as text).
- Eval records store only what isn't derivable (labels, not winners; doc_ids, not text).
- Tests: pytest, mocked at the `clients/` boundary. `tests/conftest.py` autouse fixtures swap
  in a fake embedder (a hashed bag of words) and stub snap counts, team names, and roster context, so no test hits
  the network. `tests/helpers.py` has `CFG` (repo config with `news.ranker` pinned to
  `bm25`), `with_news`, `with_news_dir`; use them instead of monkeypatching config.

## Workflow & gotchas

- **Roles.** Build mode is active: the user designs close to the code and Claude implements
  exactly what's decided, acting as a sounding board (pros and cons) without making reserved
  design calls; ask when a decision is missing; one slice at a time; discuss the design
  before implementing. (Review mode, the project default: the user implements and Claude
  specs and reviews.) In both, flag issues in either side's design.
- **Commits** only when asked; one concise line, no trailer. The user sometimes commits
  themselves: check `git log` / `git status` first. The user pushes.
- **Keep this file current** in the same change: update the affected section, and add,
  edit, or remove the decision in place (no dated log; git keeps history).
- **Keep `docs/` current** the same way: a new or changed field in `config.py`, `spec.py`, or
  `scoring.py` updates its page (type, default, effect).
- After changing the tagger, the gazetteer, position terms, or the embedding model, or to
  pick up roster moves, run `python -m ffassistant.ingest.index --rebuild`: a player's team
  and positions are fixed at tagging time.
- RotoWire's feed lists only its last 5 items, so missed polls (machine asleep) lose news
  for good. `python -m evals.coverage --week W` shows gaps before choosing an eval week;
  amber marks polls where every listed item was new.
- Eval runs refuse to resume under a different `RunMeta` (configs, samples, judge model,
  rubric; not the commit, which stays the one the run was created at). An edited override file or rubric means a new run directory. A provider batch in
  flight is recorded in `<run>/batch_id`; a mismatched fingerprint raises, so delete it to
  resubmit.
- Known leaks into frozen evals: the injury report isn't timestamped, so a later
  designation can show up (both `injuries.py` and the roster context).
- Known limitation: schedule and stats use the player's team as of the target week, so a
  mid-season trade matches past weeks to the wrong team.
- Never call `get_current_week(use_date=True)`; it's wrong for 2026. `season` is pinned in
  config.
- `--config` paths are relative to the cwd, but paths inside the config (`news_dir`,
  `embedding_cache_dir`) resolve against the repo root, so cron and launchd runs find the
  same files from anywhere.
- Stats and points-allowed must only use games before the target week; an early version
  leaked games at or after it into "recent" stats.
- Answer `max_tokens` is 8192 because thinking counts toward it; 2048 cut answers off.
- API_CONTEXT.md is the nflreadpy reference (signatures, caching, gotchas); keep it current
  rather than duplicating it here.

## Decisions

**Pipeline**
- The LLM makes the start/sit call; the planned feature-vector + decision-tree layer was
  deleted — a trained model needs labeled outcomes the project doesn't have.
- extract (LLM) -> validate (deterministic) -> answer — the extraction LLM's output is
  untrusted until checked (e.g. hallucinated ids are rejected as unknown).
- Players are resolved by the extraction LLM with the roster in context, not string
  matching — it handles nicknames, typos, punctuation, and missing suffixes.
- The resolution roster is fantasy positions only, every status — defensive namesakes (a
  CLE LB Justin Jefferson) can't clash, and reserve players are still resolvable.
- Partial answers: unresolved mentions are named and the rest answered — one bad name
  shouldn't sink the question.
- The current week comes from nflreadpy's schedule-based lookup, computed once and shared
  by extract and validate — so they agree.
- Sources return rich per-source `SourceResult[T]`, not a shared text block — each source
  keeps its structure; only `context.py` turns data into prose.
- Roster status and the injury report are both shown, and the injury line is skipped for
  `RES` / `PUP` — reserve players drop off the report, so "not on the report" would read as
  healthy.
- Kickers get raw stats and no points — nflverse doesn't score kicking. Half-PPR is the
  midpoint of standard and PPR.
- Roster context (offense starters, opponent defense starters, usage) grounds the answer
  and the judge — the LLMs' training data misjudges breakouts and fading veterans. Snap
  counts join to `gsis_id` through `load_players`' `pfr_id` crosswalk, not names.
- The roster context reads the last depth chart before the news cutoff — so a frozen eval
  run sees the same starters every time.
- The matchup line carries a small-sample, not-opponent-adjusted caveat, and the prompt says
  the rank shouldn't outweigh usage — points allowed over a few games is a noisy signal.
- Citations are ids the answer LLM returns, kept only if they were in the context — no
  invented sources reach the user.
- An `Interpreted "<mention>" as <name>` line appears whenever the mention differs from the
  roster name — the user sees what the extraction LLM assumed.
- Extraction returns a stated week as written even if invalid — validation rejects it with a
  clear error instead of the LLM silently remapping it.
- No `temperature` or other sampling parameters — Claude Haiku 5.5 and newer API versions
  reject them.
- LLM access goes through the provider-neutral `LLMClient` — stages never import an SDK, and
  batch / concurrent calls share one request type.

**News collection**
- Ingest is a standalone poll-once collector, scheduled externally — no daemon or frequency
  setting to manage.
- Feeds: RotoWire and ESPN; ProFootballTalk dropped — teaser-only descriptions.
- Only feed title and summary are stored, never linked articles; items are append-only and
  keep their raw entry fields — so they can be re-parsed later.
- `doc_id` = hash of the normalized URL; RotoWire adds the raw date — its links repeat across
  items.
- RotoWire overrides date parsing — feedparser reads `2:30:00 PM PST` as 02:30 UTC.
- SQLite with composable `NewsStore` queries, not JSONL scans — filtering and bucketing joins
  happen in SQL.
- Tagging happens at ingest with a deterministic gazetteer, not an LLM; tags are rebuildable
  from items.
- Every rostered position is tagged — opposing defenders need tags for opponent news.
- Team aliases match case-sensitively (`Bills`, not `bills`) — ordinary words mustn't tag
  teams. Cities are aliases only when unique (`Washington` yes, `New York` no).
- Shared player names tag only the players whose team the item names, else every match —
  avoids guessing while keeping coverage.
- RotoWire: players come from the title before `": "` only — its summaries use last names
  and name opponents.
- Each poll appends a `PollRecord` to `data/news/ingest.jsonl`, the one poll log and record —
  a JSONL file, since nothing queries it but the coverage view.
- Embedding models are cached in the repo's gitignored `.cache/fastembed`, not `data/` or the
  system temp — macOS can clear temp and launchd may not share it; `data/` is for what can't
  be re-downloaded.

**Retrieval**
- News cutoff = `min(now, target-week kickoff)`; no news on a bye or when the schedule fails —
  news from after the game must never reach the answer.
- Three buckets (player, team, opponent) with separate caps; an item lands in the first it
  qualifies for — teammate and opposing-defense news matter but mustn't crowd out the
  player's own.
- The player bucket is newest first under every ranker — the latest update on the player is
  what matters.
- Team and opponent buckets are ranked for relevance, and team scoping is the only filter —
  newest-K let low-relevance items crowd out important ones; relevance comes from query
  templates, not position rules.
- Query templates use the news's own vocabulary (practice participation, status words) —
  RotoWire almost never names a position (0% of items name a defensive one).
- `{team}` / `{opponent}` fill as `Cincinnati Bengals (CIN)` — news says "Bengals" or
  "Cincinnati", rarely the abbreviation.
- The team templates name every offensive position for every player — a QB's injury matters
  to an RB too.
- Ranking text always carries the tagged players' position terms (from stored tags) — without
  them a query can't tell an opposing cornerback's injury from a receiver's.
- BM25 (bm25s, English stemmer) indexes every tagged item in the window, all teams — term
  weights from a larger sample; the stemmer makes `injury` match `injuries`.
- Dense is local fastembed `BAAI/bge-small-en-v1.5` with numpy cosine over stored vectors —
  no torch, no vector database; items are embedded once at index time.
- Hybrid is reciprocal rank fusion of BM25, dense, and recency — evals showed each strong
  somewhere different, and fusing ranks avoids matching score scales. A ranker that leaves a
  candidate out gives it nothing, no penalty.
- `news.ranker` is a ranker name or a name -> weight dict (the dict is the list of fused
  rankers; override files replace it whole) — simpler than a separate hybrid section.
- Rankers implement per-query `score`, not per-item — BM25 scores the corpus once and dense
  embeds the query once.
- Rankers log their own debug detail — nothing about debugging travels in the news result.

**Evals**
- Eval samples players, not prompts — retrieval never sees the question, and answer-level
  eval is too noisy.
- Runs are frozen: each sample's `as_of` is both the cutoff's "now" and a `fetched_before`
  filter — a rerun sees exactly the same corpus.
- Judges see one flat list per config, no buckets — bucketing is a retrieval design choice
  under test.
- The LLM judge labels items and code scores them — the pairwise judge flipped on 30% of
  swapped pairs, tied near-junk lists that differed by one relevant item, and had no
  exchange rate between relevance and recency.
- Labels (with each item's `published_at`) are stored, never winners — any scoring file can
  rescore a run without LLM calls.
- No publish dates or list markers in the judge's input — recency is applied in code, so
  showing dates would count it twice.
- Invalid judge output is treated like a failed call and retried next run — a partial label
  set would bias scores.
- The judge's shuffle is seeded per player — a rerun sends identical requests, so an
  interrupted batch resumes.
- Agreement checks can draw per judge category (`--per-category`) — random draws seldom reach
  the rare categories, so their agreement goes unmeasured.
- Agreement checks draw only items some list lacks — an item in every list cancels in
  scoring, so it can't change an outcome.
- Recheck (re-label with a fresh shuffle) is the judge reliability number; link agreement is
  the grouping figure to read, since most item pairs are never grouped and inflate the pair-level rate.
- Runs record the git commit and whether the tree was dirty — a result only reproduces with
  the code that made it; the report warns when it was dirty, and older runs read "commit unknown".
- Hand checks split by what can make an outcome wrong: agreement is blind and per item,
  approval is per player with labels and scores — so a wrong outcome can be traced to labels
  or to scoring.
- Redundant items (a repeated `same_as` group in one list) cost `redundancy_penalty` — a list
  shouldn't fill its slots with the same news.
- Any number of configs per run, one labeling call per player over their union, the first
  config as baseline (`--full` for every pair) — cost doesn't grow with configs.
- Evals code and data are split (`evals/core/`, `evals/data/`) — commands stay at the top,
  everything that isn't code in one place.
- The coverage window defaults to `news.lookback_days` and lives in `evals/` — it shows what
  the answer would read, and needs the schedule's kickoffs.

**Repo**
- README is usage only; structure and design live here; `docs/` is the field reference for
  `config.yaml`, override files, specs, and `scoring.yaml`.
- Tests pin `news.ranker` to `bm25` — they mustn't break when `config.yaml` switches rankers.
