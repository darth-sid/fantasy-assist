# CLAUDE.md — Fantasy Football Start/Sit RAG Assistant

See [README.md](README.md) for setup and usage; structure and design live
here (Current edge). This file grows as process/design decisions land (see
Maintaining this file).

## Working agreement (read first)

**Roles — two modes. Check Current edge for the active one.**
- *Review mode (project default):* the user implements; Claude specs, designs, reviews.
  Don't write implementation code unless the user explicitly asks. Default output is a
  spec/contract/review.
- *Build mode:* the user drives the design close to the code and gives tight instructions;
  Claude writes the actual code and acts as a sounding board — surfacing pros/cons to
  ground the user's decisions — without making the design calls for them.

In both modes Claude flags issues in the user's design and its own. Overreach in Build mode =
making a design decision the user reserved, or gold-plating past the spec. Implement exactly
what's decided; when a decision is missing, ask rather than invent. One slice at a time.

## Code style

No huge docstrings. Utility modules (e.g. `ingest/gazetteer.py`) and their public
API functions/classes get a very short docstring, one line preferably, two at most.
If a function is genuinely complicated enough to seem to need more, ask the user rather
than writing it.

## Current edge

Structure: all code lives in the `ffassistant/` package (run with
`python -m ffassistant`; imports are absolute, `from ffassistant.x import ...`),
split into three stages plus shared plumbing: `ingest/` (stage 0, feeds -> stored
news items, independent of the other two), `resolution/` (stage 1, prompt ->
`ValidatedRequest`), `answering/` (stage 2, `ValidatedRequest` -> `Answer`, with
`answering/sources/` inside it), `clients/`, and flat `config.py` /
`__main__.py`, plus `config.yaml` at the repo root. `tests/` mirrors the package's folders (`tests/clients/`, `tests/ingest/`, `tests/resolution/`,
`tests/answering/`, `tests/answering/sources/`). Paths below are relative to
`ffassistant/`.

**Dependency rule:** `answering/` may import `resolution.models` (the
`ValidatedRequest` handoff type and its parts), and `ingest.store.NewsStore`
(reads only) and `ingest.models.NewsItem`; `resolution/` never
imports from `answering/`; `ingest/` imports nothing from `resolution/` or
`answering/`. There is no shared `contracts.py`; each type lives in the stage
that owns it.

`clients/embedding_client.py` holds raw fastembed access: `Embedder(model,
cache_dir)` with `documents(texts)` (passage embeddings) and `query(text)`
(query embedding, with the model's retrieval prefix), and
`get_embedder(model, cache_dir)`, cached per process (the first load
downloads the model into `cache_dir`; fastembed is imported only then).
Callers pass `news.embedding_cache_dir`. Tests never load it: an autouse fixture in
`tests/conftest.py` swaps in `tests/fake_embedder.FakeEmbedder` (a hashed
bag of words). `clients/nflreadpy_client.py` holds all raw nflreadpy access
(`load_depth_charts`, `load_snap_counts`, and `load_players` among the loaders), including
`get_current_week()` (nflreadpy's default schedule-based lookup, never
`use_date=True`). LLM access goes through a provider-neutral interface in
`clients/llm_client.py`: the `LLMClient` ABC. Every call is a `QueryRequest`
(`model`, `system`, `user_content`, `output_model`, `max_tokens`), the one
request type for single and bulk calls. One abstract method,
`query(request) -> StructuredResponse[T]` (raises when the reply has no
parsed output, e.g. cut off at `max_tokens`), plus two for many requests at once, both returning
results in request order with failures as `QueryError(message)` instead of
raising: `query_many(requests, workers=8, progress=False)` (concurrent `query`
calls on a thread pool; `progress` shows a tqdm bar as each finishes) and `query_batch(requests, job_file=None)` (the provider's
batch API where it has one, blocking until done; defaults to `query_many`).
The other neutral types it speaks: `SystemBlock`
(`text`, `cache: bool`, a prompt-caching hint providers may ignore),
`TokenUsage` (`input_tokens`, `output_tokens`, `cache_write_tokens`,
`cache_read_tokens`), and `StructuredResponse` (`parsed: T`, `usage:
TokenUsage`). `get_llm_client(llm)` returns the implementation named by
`llm.provider` (`get_llm_client(cfg.llm)`; anything but `"anthropic"` raises
`ValueError`); the stages do `client = get_llm_client(cfg.llm)` then `client.query(...)`,
and tests monkeypatch
`get_llm_client`. `clients/anthropic_client.py`'s `AnthropicClient` is raw SDK
access only (`messages.parse()`, no sampling parameters): it turns `SystemBlock`s into
text blocks (`cache=True` -> `cache_control` ephemeral) and the SDK usage into
`TokenUsage`. Its `query_batch` uses Message Batches: one request per
`QueryRequest` (`custom_id` = index, structured output via
`output_config.format` with `anthropic.transform_schema(output_model)`),
polls every 30 s until `ended`, and validates each result's text against
`output_model`; errored, expired, or unparseable results become `QueryError`.
It writes `{batch_id, fingerprint}` to `job_file` before polling, where
`fingerprint(requests)` (in `llm_client.py`) hashes everything the requests
send, in order. A rerun resumes that batch only if the fingerprint matches
the current requests, since results are matched back by position; a
mismatch or an unreadable job file raises (delete the file to submit anew).
The file is deleted once results are in. The SDK client is
created on first use. Prompts and Pydantic output schemas live in the stage modules that
use them. Nothing else imports either library.

`__main__.py` is orchestration only: one natural-language request ->
`extract` -> `validate` -> `answer`. The request is the optional positional
argument (`python -m ffassistant [--config path] [--debug] "question"`, parsed with
argparse), falling back to the hardcoded
`REQUEST`. It loads `.env` via `load_dotenv()`, prints the request, computes the
current week once with `get_current_week()` and passes it to both
`extract(request, current_week, debug=...)` and `validate(extracted, request,
current_week)` so they agree, then on `RequestValidationError` prints each
error and exits 1 without calling the answer stage; otherwise prints
`answer.answer`, then, if there are any citations, a `Sources:` block with one
`- <title> (<published date>): <url>` line per `Citation` (nothing extra when
there are none). The `--debug` flag turns on debug
output in order: `extract` prints the `ExtractedRequest` (each mention with
its `player_id` or null, week, scoring format) and the extract call's
`cache_write_tokens` / `cache_read_tokens`; `__main__` prints
validation's `rejected` list; `answer(validated, debug=...)` prints a `---
News ranking ---` block (per player, for the team and opponent buckets: the
ranker, `bm25` or `hybrid: bm25 1, dense 1, ...` for a dict, then each
selected item's score, date, and title, highest score first; `news: not
fetched` / `news: <status>` otherwise), then
the rendered context it already built, before the LLM call.

**Config.** Settings live in `config.yaml` at the repo root. `config.py` holds
the typed, frozen Pydantic `Config` and `load_config(path=CONFIG_PATH,
overrides=())`, which reads it, deep-merges each override file over it in
order (nested sections merge, other values replace; a `news.ranker` dict is
replaced whole, since it lists the fused rankers), and validates the result
(unknown or missing keys raise, naming the field).
`Config`: `season` (2026), `default_scoring_format` (`PPR`), `news_dir`
(`data/news`, resolved against the repo root so cwd doesn't matter under
cron), and three sections: `llm` (`LLMConfig`: `provider` `anthropic`,
`parser_model` / `answer_model` / `judge_model` all `claude-haiku-5-5`;
`judge_model` is used only by `evals.llm_judge`), `ingest`
(`IngestConfig`: `feeds`, source name -> URL), and `news` (`NewsConfig`:
`top_k` 5 (player bucket), `team_top_k` 3, `opponent_top_k` 3,
`lookback_days` 14, `max_summary_chars` 500, `ranker` (`config.yaml`
fuses `bm25`, `dense`, and `recency` at weight 1; a ranker name, `bm25`, `recency`, or `dense`, or a dict of
ranker name (`bm25` / `dense` / `recency`) -> positive weight to fuse those
rankers, the dict being the list of fused rankers, so leaving one out
excludes it; empty, unknown names, and non-positive weights raise;
`evals/data/configs/hybrid.yaml` fuses all three at weight 1), `rrf_k` (60, a
positive int, the fusion constant, used only by a dict `ranker`), the query templates `query_team` / `query_opponent` (keyword bags for
BM25) and `query_team_dense` / `query_opponent_dense` (sentences, used when
`ranker` is `dense`), all with placeholders `{player}`, `{team}`,
`{opponent}` (the last two filled as `Cincinnati Bengals (CIN)`); the team
templates name every offensive position for every player, since any of them
can change a player's outlook, `embedding_model` (`BAAI/bge-small-en-v1.5`, the
fastembed model items are embedded with), and `embedding_cache_dir`
(`.cache/fastembed`, where downloaded models live; resolved against the repo
root like `news_dir`, gitignored)). There is no current-week
pin; the current week comes from the schedule at run time. **Loaded once and
threaded down; nothing reads config from a global.** Each entry point
(`__main__.py`, `ingest/__main__.py`, the `ingest.index` CLI) calls
`load_config()` once, on the file named by its `--config path` flag (default:
the repo-root `config.yaml`; a relative path is relative to the cwd). The rule for what to pass: entry points and stage
functions take the whole `Config` (`extract`, `validate`, `answer`,
`gather_inputs`, `render_context`, `news`, `poll`, `index`); plumbing outside
the stages and small helpers take the narrowest piece
(`get_llm_client(cfg.llm)`, the `store` functions take `news_dir`,
rankers get `cfg.news` for their templates, the debug ranking print gets `cfg.news`,
`_clean_summary` gets `max_chars`). Variants are copies via
`model_copy(update=...)`; tests use `tests/helpers.py` (`CFG`, the real
config with `news.ranker` pinned to `bm25` so tests don't depend on which
ranker `config.yaml` uses, plus `with_news(**overrides)` and `with_news_dir(path)`) instead of
monkeypatching.

### Stage 0: ingest

`ingest/` is a standalone collector (`python -m ffassistant.ingest [--config path]`): one poll of
every feed in the config's `ingest.feeds` per invocation, then exit. Scheduling is external
(cron/launchd); poll frequency is not in config. It builds the news history that
retrieval reads. **Dependency rule:** `ingest/` imports nothing from
`resolution/` or `answering/` (it may use `clients/` and `config`);
`answering/` may import only `ingest.store.NewsStore` (reads only) and
`ingest.models.NewsItem`; `resolution/` imports nothing from it.

- `clients/rss_client.py`: `fetch_feed(url) -> bytes`, raw HTTP only (`requests`,
  20 s timeout, `ffassistant/0.1` User-Agent; non-200 raises).
- `ingest/store.py` is the only module that touches the news database,
  `data/news/news.db` (SQLite, WAL mode so a poll can write while an answer
  reads; created with its schema on first use). `NewsStore(news_dir)` (also
  a context manager) exposes general queries that callers compose, not one
  method per call site: `add_items(items) -> int` (INSERT OR IGNORE on
  `doc_id`; returns how many were new); `items(*, doc_ids, player, team,
  tagged, published_from, published_before, fetched_before) -> list[NewsItem]`
  (every filter optional, ANDed; `player` / `team` = tagged with that gsis_id
  / abbreviation; `tagged` = whether the tagger has run; times are a
  half-open `[from, before)` window; newest published first, ties in
  insertion order); `tags(doc_ids=None) -> list[NewsTags]` (tagged items
  only); `set_tags(tags)` (replaces each item's tags and marks it tagged);
  `replace_tags(tags)` (clears all tags and tagged marks, then writes these,
  in one transaction so a failed rebuild keeps the old tags);
  `set_vectors(model, {doc_id: vector})` (float32, replacing any existing
  vector for that model); `vectors(model, doc_ids) -> {doc_id: vector}`
  (items with none left out); and the `items(unembedded=model)` filter
  (items with no vector for that model yet). Callers pass the config's
  `news_dir`. `data/` is gitignored.
- `ingest/poll.py`: per feed independently (a failure doesn't stop the
  others) fetches, parses with `feedparser` (malformed-but-has-entries ->
  warning and use them; no entries -> logged), builds `NewsItem`s, skips
  entries with no link, and adds them with `store.add_items`, whose count of
  new rows is the feed's "new" (doc_ids already stored or repeated within
  the poll are ignored by the primary key). It first prints `[<fetched_at>]`
  (ISO 8601 UTC, the same time stamped on the items), then one status line per feed
  (`rotowire: 5 fetched, 2 new` / `espn: error: <reason>`). Then it runs the
  index catch-up and prints `index: tagged N items`, or `index: error: <reason>`
  if it fails (the items stay; the next successful catch-up tags them). Exit 1
  only if every feed failed. A second run immediately after adds nothing.
  Then it appends the poll's `PollRecord` (`ingest/models.py`: `at`, the
  poll's `fetched_at`; `feeds`, name -> `FeedPoll(fetched, new, error)`;
  `index`, `IndexRun(tagged, embedded, error)`) as one JSON line (defaults
  left out) to `data/news/ingest.jsonl` via `ingest/poll_log.py`
  (`append_poll(news_dir, record)`, `read_polls(news_dir)`, oldest first).
  That file is the poll log and record; schedulers discard stdout by default
  (redirect it to keep the readable lines) and send stderr to
  `data/ingest.err`. `FeedPoll.saturated`: every listed item was new, so
  older ones likely dropped off the feed unseen (RotoWire lists 5).
- `ingest/gazetteer.py`: `load_gazetteer(season) -> Gazetteer` from
  `load_rosters` and `load_teams`. `players`: name key -> `[(gsis_id, team)]`,
  every position, non-null `gsis_id`, latest-week row per player; a name clash
  keeps every player. `teams`: alias -> abbreviation for `team_name`,
  `team_nick`, and the city (`team_name` minus `team_nick`) only when no other
  team shares it (so `Washington` yes, `New York` / `Los Angeles` no);
  abbreviations are never aliases. Aliases keep their case and match
  **case-sensitively** (`Bills`, not `bills`), so ordinary words don't tag
  teams; player names match in any case. Only the season's roster teams are used,
  since `load_teams` also lists relocated franchises and a duplicate Rams row.
  `Gazetteer.find(text) -> Mentions` (`players`: one candidate list per
  player-name mention; `teams`: the named teams) matches whole words, longest
  name first and non-overlapping, so `Parker Washington` is a player and not
  the WAS city alias. `name_key`: lowercase, curly quotes straightened,
  periods removed, whitespace collapsed, a trailing `jr`/`sr`/`ii`/`iii`/`iv`
  removed. `positions`: gsis_id -> roster `position` (QB, WR, OL, DL, LB, DB,
  ...) from the same latest row.
- `ingest/tag.py`: `tag(item, gazetteer) -> NewsTags`, including the tagged
  players' `positions` (deduped, sorted). **Shared names:** a
  mention matching several players tags only those whose team the item names
  (a team alias in its title or summary); if none of them is named, every match
  is tagged. `rotowire`: players from the title text before the first `": "`
  only (summaries use last names and name opponents); the summary's team names
  are used only to break shared-name ties, never tagged; teams = the tagged
  players' teams. Other sources: players and team aliases found in the title or
  summary, plus the tagged players' teams. Lists are deduped and sorted.
  A player's team is their roster team at tagging time, so a traded player's
  old items move only on `--rebuild`.
- `ingest/index.py` (`python -m ffassistant.ingest.index [--rebuild] [--config path]`):
  `index(cfg, rebuild=False) -> (tagged, embedded)`. Default is catch-up:
  tags `store.items(tagged=False)` and `set_tags`, then embeds
  `store.items(unembedded=news.embedding_model)` and `set_vectors`;
  `--rebuild` re-tags (`replace_tags`) and re-embeds every item (after a
  tagger or model change, or to pick up roster moves). Tags are saved before
  embedding starts, since the embedded text uses them, and the model only
  loads when there's something to embed. `embedding_text(item, tags)` is the
  title plus `item.body` (the summary without RotoWire's boilerplate), not
  truncated, plus the tagged players' `NewsTags.position_text`. Prints `tagged N items,
  embedded M` (poll prints the same after `index:`).
- `ingest/migrate.py` (`python -m ffassistant.ingest.migrate [--config
  path]`): one-off import of the old `data/news/items.jsonl` into the
  database (stored doc_ids skipped, so safe to rerun), then `index --rebuild`
  regenerates the tags rather than importing `tags.jsonl`. The JSONL files
  are left in place. (`ingest.jsonl` beside them is the poll log, above.)
- `ingest/overrides.py`: two independent per-feed override registries keyed by
  the `ingest.feeds` key; a feed with no entry uses the defaults. `DATE_PARSERS[key]`
  (raw date string -> aware datetime) replaces feedparser's date parse, and
  `ID_KEYS[key]` ((url, raw date) -> string hashed into `doc_id`) replaces the
  default of the URL alone. **Adding a feed:** fetch it and check item count,
  date span, description quality, link uniqueness, and whether feedparser parses
  its dates correctly; register an override only for what fails; record the
  findings in API_CONTEXT.md.
- Storage: `data/news/news.db`, two tables. `items` (`doc_id` primary key,
  `url`, `source`, `title`, `summary`, `published_at`, `fetched_at` (ISO
  8601 UTC strings, which order correctly as text), `raw` (JSON), `tagged`
  (0 / 1)): append-only, kept forever, no raw XML snapshots. `tags`
  (`doc_id`, `kind` `player` | `team` | `position`, `value` gsis_id |
  abbreviation | roster position;
  primary key all three): rebuildable from the items at any time. An item
  with no mentions is `tagged = 1` with no tag rows. `embeddings` (`doc_id`,
  `model`, `vector` float32 BLOB; primary key `(doc_id, model)`, so a model
  change keeps the old vectors and is visible). Indexes on
  `items(published_at)` and `tags(kind, value)`.
- `NewsItem`: `doc_id` (first 16 hex of sha256 of the normalized URL; for
  feeds with an `ID_KEYS` override, of that override's key; RotoWire: `url + "\n" + raw date string`), `url` (stripped,
  `#fragment` removed, nothing else), `source` (the `ingest.feeds` key), `title` and
  `summary` (plain text: tags stripped, entities decoded, whitespace
  collapsed), `published_at` (ISO 8601 UTC; falls back to `fetched_at` when the
  date is missing or unparseable), `fetched_at` (poll time, ISO 8601 UTC),
  `raw` (`title`, `summary`, `link`, `published` as feedparser returned them).
- Only feed title and summary are stored; linked articles are never fetched.
  Chunking and embeddings are later steps, not in ingest.

### Stage 1: resolution

Request data model (`resolution/models.py`):
- `ExtractedRequest` (Pydantic, the extraction LLM's output schema):
  `players: list[ExtractedPlayer]` (`mention` as the user wrote it,
  `player_id: str | None` = a `gsis_id`), `week: int | None`,
  `scoring_format: str | None`.
- `ValidatedRequest`: `raw_prompt`, `season`, `week`,
  `scoring_format: ScoringFormat` (`Literal["PPR", "Half-PPR", "Standard"]`),
  `players: list[ValidPlayer]` (`mention`, `player_id`, `full_name`,
  `position`), `rejected: list[RejectedMention]` (`mention`, `reason`).
- `RequestValidationError(errors: list[str])`.

`resolution/roster.py`: `load_fantasy_roster(season)` loads `load_rosters`,
filters to QB/RB/WR/TE/K with a non-null `gsis_id`, keeps the latest-week row
per `gsis_id`, every status included (reserve/IR players are resolvable), and
returns `dict[gsis_id, RosterPlayer]` (`gsis_id`, `full_name`, `team`,
`position`, `status`) sorted by name — the lookup validation uses.
`render_roster` renders a header plus one `gsis_id | full_name | team |
position | status` line per player.

`resolution/extract.py`: `extract(prompt, current_week, debug=False) ->
ExtractedRequest`. **Players are resolved by the LLM with the roster in
context, not by string matching.** Two system blocks: instructions (with
`season` and the passed-in current week), then the rendered roster in its own block with `cache_control` (ephemeral) so repeat
calls hit the prompt cache. The instructions: map each mention to a roster
`gsis_id`, trying hard on nicknames, typos, punctuation, and missing suffixes,
null only with no reasonable match; resolve relative weeks from the current week,
return a stated week as written even if invalid (validation rejects it), null
if none stated; normalize common scoring phrasings to `PPR` / `Half-PPR` /
`Standard`, pass anything else through, null if none stated.

`resolution/validate.py`: `validate(extracted, raw_prompt, current_week) ->
ValidatedRequest`. Request-level errors are collected and raised together as
`RequestValidationError` (nothing is answered): no players extracted; week
outside 1 to 18; scoring format not one of the three; every mention rejected
(one `could not resolve "<mention>": <reason>` error each). Defaults when null:
week = the passed-in current week, scoring format =
`default_scoring_format`. Player-level (collected in `rejected`, the rest still answered): `player_id` null ->
"no matching player found"; `player_id` not in the roster -> "unknown player
id" (catches hallucinated ids); a repeated `player_id` keeps the first and
drops the duplicate silently.

### Stage 2: answering

`answering/models.py` holds `ResolvedContext` (`player_id`, `player_name`,
`team`, `position`, `roster_status`, `season`, `week`, `scoring_format`),
`SourceResult[T]`, `PlayerInputs(ctx, recent_stats, schedule, defense,
injuries, news, team_context)` (`news` and `team_context` are None when not
fetched because of a target-week BYE or a schedule that isn't `ok`), `Citation`
(`doc_id`, `title`, `published_at`, `url`; decoupled from `NewsEntry`, with
the adapter `Citation.from_news_entry` living alongside it in the models), and
`Answer`.

`answering/player_context.py`: `player_context(player, season, week,
scoring_format) -> ResolvedContext`. Team and `roster_status` come from the
player's roster row with the latest `week <= target week` (falling back to the
earliest row); `player_name` and `position` come from the `ValidPlayer`.

`answering/generate.py`: `answer(validated, debug=False, now=None) -> Answer`
is the stage entry point. `gather_inputs(validated, now=None)` builds a
`PlayerInputs` per valid player (`now` defaults to the current UTC time and is
injectable for tests); `render_context` turns them into the text context, sent
via `query` (`llm.answer_model`) with a `GeneratedAnswer` output
schema (`answer`, `cited_doc_ids`). **News cutoff:** `news_cutoff(schedule,
week, now)` (in `sources/schedule.py`) = `min(now, kickoff of the target-week game)`, so upcoming weeks use
now and past weeks use that game's kickoff; it is None (news not fetched) when
the schedule isn't `ok` (no safe cutoff) or the target week is a BYE. After
generation, `cited_doc_ids` not among the rendered news items are dropped
deterministically, and the rest become `Citation`s via
`Citation.from_news_entry`. `Answer`:
`answer: str` (markdown, format chosen by the LLM to fit the question) and
`citations: list[Citation]`. **The LLM makes the start/sit call.**

Sources: `answering/sources/*.py` implement `(ctx: ResolvedContext) ->
SourceResult[T]`, where `T` is a rich, source-specific data type the branch
defines itself — branches are not forced into a shared text-block output beyond
the `SourceResult` envelope (`source`, `status`, `as_of`, `data`, `error`).
- `recent_stats.py` (`RecentStatsData`): REG games strictly before `ctx.week`,
  every game stamped with `"fantasy_points"` (standard) and
  `"fantasy_points_ppr"` regardless of position, alongside position-specific raw
  stats, plus `target_share` (WR / TE / RB) and `snap_pct` (offense share,
  from `snaps.snap_pcts`, when the game has one).
- `snaps.py`: `snap_pcts(season)` → REG `gsis_id`, `week`, `offense_pct`,
  `defense_pct` (fractions). Snap counts are keyed by PFR id, so they're
  joined to `gsis_id` through `load_players()`' `pfr_id` (2,055 of 2,058
  2026 players match; the rest have no snap share).
- `team_context.py` (`TeamContextData`: `week`, `subject_slot`, `offense`,
  `defense`, each a `TeamUnit(team, depth_as_of, players)` of
  `TeamPlayer(slot, name, usage, injury)`): `team_context(ctx, opponent,
  cutoff)` grounds the LLMs in this season, since a breakout player may mean
  nothing to them and a famous name may have a small role. From each team's
  last depth chart snapshot before `cutoff` (the news cutoff, so evals stay
  frozen): the player's offense QB1, RB1, RB2, WR1-WR3 (WR ranks run across
  all receivers), TE1, and the line (LT, LG, C, RG, RT; slots named without
  a rank), the player left out but their slot kept as
  `subject_slot`; and the opponent's base-defense rank-1 starters plus the
  nickel back. `summarize(games, group) -> Usage` (`games`, `points_pg`
  (standard, PPR; None for linemen and defenders), `rates` (`Rate(label, season, last3,
  share)`), `totals`) over REG games before `ctx.week` (a game = a stat row or
  snaps on that side; missing stats count 0, a stat no game has is left out;
  last 3 = the player's last 3 games): WR / TE target share and targets/g,
  RB carries/g and targets/g, QB points only, linemen nothing, plus snap
  share; defenders get
  snap share and season sacks, QB hits, INT, PD. `injury` is this week's
  designation (`Out (Knee)`), None when not designated. Known leak: the
  injury report isn't timestamped, so a frozen eval can see a later
  designation (same as `injuries.py`). Not fetched when news isn't.
- `schedule.py` (`ScheduleData`): `team` plus one `ScheduleWeek` (`week`,
  `opponent`, `home`, `played`, `kickoff`) per week 1..`ctx.week`, from that
  season's REG games involving `ctx.team`. `opponent=None` means bye; `played`
  comes from `result` being non-null; `kickoff` is ISO 8601 UTC from `gameday` +
  `gametime` read as `America/New_York` local time (midnight Eastern when
  `gametime` is null), None on a bye. Also `target_week(schedule, week)` (that
  week's `ScheduleWeek`, None when the schedule isn't `ok`) and `news_cutoff`
  (above), pure helpers over a loaded schedule that `generate.py` and
  `evals/core/pairs.py` both use. Known simplification: it uses the player's team as of
  the target week, so a player traded mid-season gets past weeks matched against
  the wrong team's schedule.
- `defense.py` (`DefenseData`: `position`, `rows: list[DefenseRow]`): the league
  table of fantasy points each defense allowed to `ctx.position`: REG games
  strictly before `ctx.week`, summed per `(opponent_team, week)` across that
  position's players, then averaged per defense (`DefenseRow`: `team`, `games`,
  `standard_pg`, `ppr_pg`). No rows (e.g. Week 1) is `status="empty"`.
- `injuries.py` (`InjuryData`: `week`, `entry: InjuryEntry | None`): the
  `load_injuries` rows for `week == ctx.week` and `team == ctx.team`. No rows
  for the team that week is `status="empty"` (report not out yet, or bye).
  Otherwise `ok`, with `entry=None` meaning the team reported and the player
  isn't on it. `InjuryEntry`: `report_status` (`Out` / `Doubtful` /
  `Questionable`, or null = listed without a game designation),
  `primary_injury`, `practice_status`. Reserve-list players drop off the
  report, which is why roster status is shown too.
- `news.py` (`NewsData`: `cutoff`, `player`, `team`, `opponent`, each a
  `list[NewsEntry]`; `NewsEntry`: `doc_id`, `source`, `published_at`, `title`,
  `summary`, `url`, `score` (the ranker's score, the publish timestamp for
  the player bucket, the fused score for hybrid, None for entries rebuilt
  from doc_ids; never rendered into the context)): `news(ctx, opponent, cutoff, cfg,
  fetched_before=None)`, the one source that takes extra arguments (the
  target-week opponent, the cutoff, the config, and an optional
  `fetched_before` that also drops items with `fetched_at >= fetched_before`,
  freezing the corpus at a point in time; the answer path never sets it).
  Retrieval over the ingest-time tags; team scoping is the only filter. The
  buckets come from store queries over the window `cutoff -
  news.lookback_days <= published_at < cutoff` (plus `fetched_before`): the
  player bucket is `store.items(player=ctx.player_id)`, the team bucket
  `store.items(team=ctx.team)`, the opponent bucket `store.items(team=opponent)`,
  each minus items already in an earlier bucket, so an item lands in the
  first bucket it qualifies for (player, then team, then opponent); untagged
  items match none. The BM25 corpus is `store.items(tagged=True)` over the
  same window.
  The player bucket is always newest first whatever `news.ranker` says (the
  newest update about the player is what matters): `RecencyRanker(corpus)`'s
  `top_k`, capped at `news.top_k`. The team and opponent buckets are
  ranked by `news.ranker` for a `Query` per bucket (`_query(ctx, opponent,
  bucket, names)`: the bucket, the player, and the team and opponent as
  labels, where `names` is `team_names()`, abbreviation -> full name from
  `load_teams`, so they read `Cincinnati Bengals (CIN)` and match news that
  names the team either way; an unknown abbreviation is left as is); each
  ranker fills its own templates from it, capped at `news.team_top_k` /
  `news.opponent_top_k`,
  then rendered newest first. Summaries
  have RotoWire's trailing `Visit RotoWire.com for more analysis on this
  update.` stripped, then are truncated to `news.max_summary_chars` plus `...`.
  `status="empty"` only when all three buckets are empty (including missing
  files); `as_of` is the cutoff. Out of scope: the RotoWire id crosswalk.

`answering/ranking/` is a package, one module per ranker. `base.py` holds what
they share: `RankDoc` (`doc_id`, `text`, `published_at`), `Query` (`bucket`,
`player`, `team`, `opponent`: what a query is built from, not its text;
`fill(template)`), and the `Ranker` ABC (a `name`; constructed once over a
corpus, any index built in `__init__`; a ranker that queries reads its own
templates from `NewsConfig` when built). A ranker
only implements `score(query, candidates) -> list[(RankDoc, score)]`, in any
order, leaving out candidates it won't rank (scoring is per query, not per
item, so BM25 scores the corpus once and dense embeds the query once). The
base's `top_k(query, candidates, k)` orders them (highest score first, ties
to the newer document) and keeps the first k, or all of them when `k < 0`;
there's no separate `rank`. `news` uses `top_k` to cap all three buckets.
`best_first(scored, k)` is that ordering on its own, for a ranker that
overrides `top_k`. Rankers log their own debug detail to the `ffassistant`
logger (DEBUG; `python -m ffassistant --debug` sends it to stdout, without
other libraries' debug output): BM25 and dense log the query text they
filled (`bm25 team query: ...`), and hybrid logs each kept item's part ranks.
Nothing about debugging travels in the news result. The package exports `Query`, `RankDoc`, `Ranker`, and the
rankers. `news()` has one path for every ranker: `_build_ranker(news.ranker,
...)` builds it once per request (an unknown name is a news `error`), and
both buckets call its `top_k` with their `Query`, so no index is rebuilt
between queries. For a dict it builds each named ranker (only those, so
leaving out `dense` never loads the embedding model) and wraps them in a
`HybridRanker` with their weights and `news.rrf_k`; nothing else in
`news()` knows it's a hybrid.
`hybrid.py` `HybridRanker(corpus, parts, rrf_k)`, parts a list of
`(ranker, weight)`: reciprocal rank fusion, `score(d) = sum over parts of
weight / (rrf_k + rank(d))`, rank 1-based among the candidates that part
scored; every part gets the same `Query` and fills its own templates. Ranks, not raw scores,
so BM25's unbounded scores, cosine similarities, and timestamps never share
a scale. A candidate a component leaves out (BM25 score 0, dense with no
vector) gets nothing from it, no penalty, and can still rank through the
others; one no part scores is left out. `ranks(query, candidates)` gives each
part's rank, from each part's `top_k`; rank positions are hybrid-only, not on
the base `Ranker`. Its `top_k` ranks each part once, fuses, orders with
`best_first` (ties to the newer document), and logs each kept item's line,
`hybrid team 0.0479 [doc_id] <text> (bm25 #4 · dense #1 · recency #3)`, `-`
where a part left it out.
`recency.py` `RecencyRanker`: score = publish timestamp, query and corpus
ignored. `dense.py` `DenseRanker(corpus, vectors, embedder, cfg)` (the
`query_*_dense` sentence templates): cosine
similarity between the embedded query and each candidate's stored vector,
in numpy; candidates without a vector are left out, and there's no zero
cutoff, so buckets fill to their cap. `news()` reads the window corpus's
vectors from the store for `news.embedding_model` and loads the embedder
(`clients/embedding_client.get_embedder`) only on the `dense` branch. `bm25.py` `BM25Ranker(corpus, cfg)` (the `query_team` / `query_opponent`
keyword templates; `bm25s`, default lucene BM25, its English
stopwords, the PyStemmer English stemmer on both documents and queries): the
index is built over the whole corpus, i.e. every tagged item in the lookback
window across all teams, so term weights come from a larger sample than one
bucket; scores are then read for the bucket's candidates, and zero scores are
dropped.
Document text is `title + " " + cleaned summary + " " + NewsTags.position_text`
(the item's stored tags), and the dense vectors are embedded with the same
position terms (`embedding_text`). No roster is loaded at ranking time:
positions come from the tags. `NewsTags.position_text`
(`ingest/models.py`) turns the tagged players' positions into words, e.g. DB
-> `cornerback safety secondary defense`, WR -> `wide receiver offense`, each
word once, specialists none; the map is a constant there, not config.
RotoWire items almost never name a position, so without it a query can't
tell an opposing cornerback's injury from an opposing receiver's.

`answering/context.py`: `render_context(validated, players)` renders the raw
prompt, week, and scoring format, then one `Could not resolve "<mention>":
<reason>` line per rejected mention, then per player a `name (team)` header.
When the normalized mention (lowercase, straight quotes, collapsed whitespace)
differs from the normalized full name, the header is followed by
`Interpreted "CeeDee Lam" as CeeDee Lamb (DAL WR)`. Then, for any
`roster_status` other than `ACT`, `Roster status: RES (reserve list, not
available to play)` (known codes: `RES` reserve list, not available to play;
`INA` inactive; `PUP` physically unable to perform list, not available to
play; `CUT` released; `DEV` practice squad; `RET` retired; anything else is
`(unrecognized status code)`). Then the injury line, skipped when the roster
status is `RES` or `PUP` (reserve players drop off the report, so "not on the
report" would read as healthy) and when the target
week is a BYE: `Injury report (Week 7): Questionable (Groin). Practice:
Limited Participation in Practice`, `Injury report (Week 7): no game
designation. Practice: ...` (listed, no designation), `Not on the Week 7
injury report`, `Week 7 injury report not available yet` (`empty`), or `Week 7
injury report failed to load: <error>`; the `(injury)` and `Practice: ...`
parts are omitted when null. When the schedule loaded,
next comes the target week (`Week 7: vs IND`, `Week 7: @ BAL`, or `Week 7:
BYE`), then the matchup lines (below), then one line per past week
1..`ctx.week - 1` merging schedule and stats: `Week 6: BYE`; the stats line if
the team played and the player has a stat row; `Week 4 vs MIA: did not play` if
the team played and the player has none; `Week 6 @ SF: game not yet played,
stats pending` if the game has no result yet. Past-week lines use `vs` for home
and `@` for away from the schedule's `home` flag, like the target week line. If `recent_stats` errored while
the schedule loaded, the error line is rendered and played weeks show `stats
unavailable` instead of "did not play". If the schedule is `empty`/`error`, an
explicit line says so (with the error string) and rendering falls back to
stats-only lines, which always use `vs`. Each stats line shows only the points for the request's
scoring format, labeled (e.g. `fantasy_points (Half-PPR)=15.4`); Half-PPR is
derived as the midpoint of standard and PPR. The matchup line, e.g.
`Matchup: BAL has allowed 34.1 PPR points per game to WRs (rank 5 of 32, 1 = most allowed, league avg 30.2, 6 games)`,
is followed by a fixed small-sample / not-opponent-adjusted caveat line. Its
per-game value uses the same format rule (`_points_for_format`). Rank is
competition-style (ties share a rank) over values rounded to the displayed 0.1;
league avg is the mean of the teams' per-game values. Fallbacks: no line on a
target-week BYE; `Matchup unavailable: no target-week opponent` when the
schedule didn't load (it follows the schedule failure line); `Matchup
unavailable: defense failed to load: <error>` / `Matchup unavailable: no
points-allowed data for WRs before Week 7` for defense `error`/`empty`;
`Matchup unavailable: no games found for <TEAM> defense` when the opponent has
no row; and `Matchup unavailable for kickers ...` when `ctx.position == "K"`.
After the matchup lines comes the roster context, `render_team_context(data,
player_name, scoring_format)` (shared with evals): `<TEAM> offense starters,
<player> is WR1 (depth chart 2026-11-27):` then one `  WR2 <name>: 14.0 PPR
pts/g in 10 games; target share 21% (last 3: 24%); 7.5 targets/g (last 3:
8.3); snaps 88% (last 3: 91%) — Questionable (Hamstring)` line per starter
(`usage_text`; points in the request's format), then `<OPP> defense starters
(...)` with `  LCB <name>: 11 games; snaps 97% (last 3: 97%); 0 sacks, 0 QB
hits, 1 INT, 3 PD`; `<TEAM> offense starters: no depth chart before the news
cutoff` without a snapshot; `Team context failed to load: <error>` on error.
Then (and after the schedule failure / matchup line in the
stats-only fallback) come the news lines: `News (most recent first, before
2026-11-15 18:00 UTC, last 14 days):`, then three groups in order, `About
<player name>:`, `<TEAM> team news:`, `Opponent (<OPP>) news:`, each followed
by one `- [<doc_id>] 2026-11-13 21:30 UTC, rotowire: <title>. <summary>` line
per item (title only when the summary is empty) or `- none`; `No news found in the 14 days before <cutoff>` (`empty`); `News
failed to load: <error>` (`error`); `News unavailable: schedule failed to load,
so no safe cutoff` when not fetched because the schedule isn't `ok`; nothing on
a target-week BYE. Before the per-week stat lines, a skill player gets
`Season before Week 7: 15.0 PPR pts/g in 4 games; target share 28% (last 3:
30%); ...` (`summarize` over their own games); per-week lines show
`target_share` and `snap_pct` as percentages.
Kickers get raw stats with no points value plus one `fantasy points unavailable
for kickers ...` line, since nflverse doesn't score kicking. `status="empty"`
and `status="error"` render as explicit lines — a player never silently
disappears.

Working mode: **Build** — the user designs, Claude implements to spec.

### Evals

`evals/` is a top-level package beside `ffassistant/` for offline evaluation
(`python -m evals.<tool>`). It may import anything in `ffassistant`;
`ffassistant` never imports `evals`. Layout: the commands at the top
(`generate.py`, `compare.py`, the `llm_judge/` package), what they share in
`evals/core/` (`models`, `pairs`, `run_store`, `spec`, `stats`, `tui`,
`cli`; imported as `evals.core.<module>`), and everything that isn't code in
`evals/data/` (`configs/`, `specs/`, `scoring.yaml`, and the gitignored
`runs/`). Tests are in `tests/evals/`, mirroring it (`tests/evals/core/`;
shared fakes in `tests/evals/helpers.py`).
`evals/data/scoring.yaml` is the LLM-label scoring file (below).

**Specs** (`evals/core/spec.py`): an LLM eval is a stored spec,
`evals/data/specs/<name>.yaml`, loaded by `load_spec(path) -> EvalSpec`: `week`,
`n` (30), `seed` (0), `min_ppg` (5.0), `recheck` (5; labeled samples
re-labeled for judge reliability, 0 skips it), and `configs`, name ->
overrides merged over the base config, each an override file (a path from the
repo root, e.g. `evals/data/configs/dense.yaml`) or the same overrides inline;
spec order is kept and the first is the baseline; at least two; unknown keys
raise. `spec.overrides()` reads the files, giving name -> override data.
`load_config` takes inline override dicts as well as files. Override files
live in `evals/data/configs/` (`bm25.yaml`, `recency.yaml`, `dense.yaml`, each
just `news: {ranker: ...}`, and `hybrid.yaml`, `news: {ranker: {bm25: 1,
dense: 1, recency: 1}}`). `evals/data/specs/rankers.yaml` compares the rankers.

**Records** (`evals/core/models.py`) store only what isn't derivable.
- `EvalSample`: `season`, `week`, `as_of` (generation time, ISO 8601 UTC),
  `gsis_id` (unique within a samples file, so it keys every record),
  `full_name`, `position`.
- `RunMeta`: `samples` (the samples file path), `configs` (name -> the
  override data merged over the base, in order; the first is the
  baseline), `judge_model` and `rubric_version` (both None for human runs;
  `rubric_version` is `judge.RUBRIC_VERSION`, a hash of the rubric text and
  the category list). Stored once per run directory, so resuming with other
  configs (including an edited override file), samples, judge model, or
  rubric is refused.
- `Judgment` (human `compare` only): `gsis_id`, `cutoff`, `a`, `b` (each
  side's doc_ids, one flat list in retrieved order), `winner` (`a` / `b` /
  `tie`, `Outcome`). Identical sides are recorded as a tie without being
  judged; `judgment.identical` (`a == b`) derives it.
- `Category`: `player_role`, `own_offense`, `opponent_defense`,
  `game_context`, `unrelated` (priority order; `CATEGORIES` lists them).
- `SampleLabels`: the LLM's record per sample: `gsis_id`, `cutoff`, `lists`
  (config name -> doc_ids in retrieved order), `shown_order` (doc_ids in the
  order the judge saw them), `items` (`ItemLabel`: `doc_id`, `published_at`
  (copied from the item at labeling time, never shown to the judge, so
  scoring needs no news store), `category`, `same_as_doc_id`, `reason`), one
  per item in the union of every list. Labels, not winners: scores are
  always computed from labels plus a scoring file. `identical` = every list
  the same; such samples have empty `shown_order` and `items`.
- `ItemAgreement`: `gsis_id`, `doc_id`, `human` (your category for that
  item; the judge's is read from the labels when the summary is printed).
- `ApprovalJudgment`: `gsis_id`, `approved` (whether the judge's labels and
  the scores they give were acceptable for that player).

**Storage** (`evals/core/run_store.py`) owns every eval file path; nothing else
names a file. `spec_run_dir(spec_path)` is `evals/data/runs/<spec name>`, and
`samples_path(run_dir)` its `samples.jsonl` (drawn once and kept, so the run
judges the same frozen players however often it's resumed).
`load_samples(path)` / `write_samples(path, samples)` for samples files.
`RunStore` is one run directory: `RunStore.create(run_dir, meta)` starts a
run, writing `meta.json`, or resumes one, refusing if its `RunMeta` differs;
`RunStore.open(run_dir)` opens an existing run. Then `store.meta`,
`store.samples()` (the samples file `meta.json` points at),
`store.judgments()` / `store.append_judgments(records)` (human runs,
`judgments.jsonl`, appended and flushed per record), `store.labels()` /
`store.append_labels(records)` (LLM runs, `labels.jsonl`),
`store.agreements()` / `store.append_agreements(records)`
(`agreement.jsonl`), `store.approvals()` / `store.append_approvals(records)`
(`approval.jsonl`), and `store.batch_file` (where a provider batch records
its id while in flight).

**Module layering** (no tool imports another tool): in `core/`, `models`, `stats` (also
`win_rate_line`), `run_store` (models only), `spec`, `cli` (`compare`'s `-a`
/ `-b`), `tui` (no `evals` imports), `pairs` (models, `tui` for `Prompt`, and
`ffassistant`), then the tools `generate` (also `draw_samples`, which the
LLM judge uses), `compare`, and the `llm_judge` package (`scoring` (models
only), `report` (scoring, run_store), `judge` (report, scoring, pairs, spec,
generate), `review`, and its two checks `agreement` and `approval` (scoring,
report, review; neither imports `judge`)).

`evals/core/pairs.py` is what every judging tool shares, so a human and the LLM see
the same text. **Eval never sees news buckets**: a list is one flat list of
`NewsEntry`s, the player, team, and opponent buckets concatenated in retrieved
order without headings, since bucketing is a retrieval design choice.
`retrieve(sample, cfgs) -> Retrieval | None` (cfgs: name -> `Config`) builds
the player's context and schedule, cutoff = `news_cutoff(schedule, week,
as_of)`, and runs `news(..., fetched_before=as_of)` under every config, so
every session judges exactly the same items; None, with a printed reason, on a
bye, no schedule, or a news error (the sample is skipped, and a rerun retries
it). `Retrieval`: `sample`, `team`, `opponent`, `cutoff`, `lists` (name ->
flat list), `roster_lines` (the answer's roster context for that player and
cutoff, `render_team_context`, or a failed-to-load line), `identical` (every
list the same doc_ids in the same order), and `union()` (every list's items,
each once). `doc_ids(entries)`; `rebuild(sample, lists, cfg)` rebuilds a
retrieval from recorded doc_ids via the news store and `news.news_entry`,
recomputing team / opponent / cutoff from the schedule (None, with a reason,
if an item is gone). `render_lists(retrieval, order, labels)` is the header
line (player, team, position, week, opponent, cutoff), then the items every
list has, shown once under IN BOTH LISTS / IN EVERY LIST (newest first, so
the block is the same whatever the order), then each list's other items
under its label (no config names); `render_pair(retrieval, first)` is that
for configs `a` and `b` as FIRST and SECOND (`compare`), and approval shows
every list as LIST 1..N. `render_items(retrieval, entries)` is the LLM
judge's view: the header (no cutoff), the `roster_lines`, and the items
numbered, without publish dates or list markers; the agreement check shows
one item this way, so you see it as the judge did. `winner(choice, first)`
maps first / second / tie back to a / b / tie; `check_seasons` (a sample
season that differs from a config's raises).

`evals/core/tui.py` knows nothing about judging: `ask(title, body, prompt,
read_key)` prints a titled block and returns the answer the first mapped key
stands for (other keys ignored); a `Prompt(keys, help)` says which keys mean
what; `read_key` reads one key in cbreak mode, arrows as `left` / `right` /
`up` / `down`. The key specs live with the choices they produce: `pairs.PICK`
(← first, → second, ↑ / ↓ tie, `q` quit; `winner` maps it back to a config)
for the blind pair tool, `agreement.CATEGORY_PICK` (`1`-`5`, `q`),
`approval.APPROVE` (`y` / `n` / `q`).

- `Makefile` (repo root): `make eval SPEC=<name> [SYNC=1]` runs
  `evals.llm_judge evals/data/specs/<name>.yaml`; `make report SPEC=<name>
  [SCORING=path] [FULL=1]`, `make agreement SPEC=<name>` and `make approval
  SPEC=<name>` (`CHECK_N=20`) run on `evals/data/runs/<name>`. `SPEC` is
  required.
- `evals/generate.py`: samples players, not prompts, since retrieval never
  sees the question text. `draw_samples(cfg, week, n, seed, min_ppg)`:
  eligible players are the fantasy roster's `ACT` players whose team plays
  in `week` (`teams_playing`, so no byes), weighted by the square of their
  PPR points per game in REG weeks before `week` (`player_weights`); players
  under `min_ppg` are never drawn. `sample_players` draws `n` distinct
  players by weight without replacement (more than are eligible raises),
  pinned to now (`as_of`). Same seed, same players. `python -m
  evals.generate --week W [-n 30] [--seed 0] [--min-ppg 5.0] [--config path]
  -o samples.jsonl` writes a samples file for `compare`; the LLM judge draws
  its own from the spec.
- `evals/compare.py` (`python -m evals.compare samples.jsonl [--config base]
  -a A.yaml -b B.yaml -o evals/data/runs/<name>`): blind human A/B of two
  configs' news, one judgment per sample. `Comparison(cfg_a, cfg_b, meta,
  read_key, rng).run(samples, run_dir)` runs `retrieve` with configs `a` and
  `b`, records identical pairs as a tie without asking, and otherwise picks
  which config goes first at random, asks, and records the winner. Each
  judgment is appended as it's made; a rerun skips judged samples. `meta`
  records both override files' data keyed by their paths. At the end it
  prints the A wins, B wins, ties, and identical counts with the config
  paths, then A's win rate excluding ties and identicals with a Wilson 95%
  interval and a two-sided exact sign test p-value (`evals/core/stats.py`:
  `wilson_interval`, `sign_test`; stdlib only).
- `evals/coverage.py` (`python -m evals.coverage [--week W] [--days N]
  [--config path]`): which polls ran in the news a week's samples read, to
  pick weeks worth sampling. `week_window(schedules, week, window_days,
  now)`: per game, cutoff = `min(now, kickoff)` (`schedule.kickoff`), and the
  range runs from the earliest cutoff minus the window to the latest cutoff;
  week defaults to `get_current_week()` and the window to
  `news.lookback_days`, the answer's own lookback. Prints a day x hour grid in local
  time from `read_polls`, one mark per 15-minute slot in time order, four
  per hour (`Hour.slots`, by `minute // 15`): on a terminal a `█` colored
  green (ran), amber (ran with a saturated feed), or red (no poll); piped or
  with `NO_COLOR`, `█` / `!` / `·`. Blank = outside the range or before the
  first record. Below it, the share of 15-minute slots that ran (counted from the first record),
  the longest gap, and saturated polls per feed.
- `evals/llm_judge/` is a package: `judge.py` (run as `python -m
  evals.llm_judge`, via `__main__.py`), `scoring.py`, `report.py`,
  `review.py`, `agreement.py`, `approval.py`. **The LLM only labels what
  each item is about; code applies weights, recency, and de-duplication and
  computes the scores**, so there's no position bias to measure, the
  weighting is explicit, a run can be rescored without new calls, and any
  number of configs costs one labeling call per player.
- `evals/llm_judge/judge.py` (`python -m evals.llm_judge
  evals/data/specs/<name>.yaml [--config base] [--sync] [--workers 8]`): loads the
  spec, builds each config (base plus its overrides), draws the samples into
  the run directory once (`draw_samples`), then labels, prints the report,
  and rechecks `spec.recheck` samples. Judge model = the base config's
  `llm.judge_model`, recorded in `meta.json` with `rubric_version`.
  `LLMJudge(cfgs, meta, client, rng).run(samples, run_dir, sync, workers)`:
  a sample whose lists are all the same is recorded without a call (no
  items); every other sample is one request over the union of every
  config's list. Its input (`render_items`) is a header (player, team,
  position, week, opponent), the roster context, then that union, deduped
  by `doc_id`, shuffled with `random.Random(gsis_id)` (`shown_items`; seeded
  so a rerun sends the same requests and can resume a batch), numbered
  1..n, each `source: title. summary`. No publish dates (recency is applied
  in code, so showing them would count it twice) and nothing saying which
  list an item came from. The `RUBRIC` (cached system block) tells it to
  judge who matters from the starters block, not its memory of a player,
  defines the five categories for this player and week (pick the first that
  applies) and `same_as` (an earlier id reporting the same news from another
  outlet or wording; a later update on the same subject is not `same_as`).
  Output schema `JudgeLabels(items: list[ItemVerdict(id, category, same_as,
  reason)])`, `MAX_TOKENS = 4096`. `check_labels(verdict, n)` rejects
  missing, repeated, or unknown ids and a `same_as` pointing at itself or a
  missing id; an invalid reply is treated like a failed call: the sample
  isn't written and the next run retries it. `to_labels` converts ids to
  doc_ids. Requests go through `client.query_batch` (job file
  `<run>/batch_id`) or, with `--sync`, `client.query_many(...,
  progress=True)`. `LLMJudge.recheck(samples, run_dir, n, ...)` re-labels n
  random labeled samples (rebuilt from their doc_ids) with a fresh shuffle
  from `rng`, leaves `labels.jsonl` alone, and gives `label_agreement` as
  `Recheck`: category agreement (share of items given the same category) and
  grouping agreement (share of item pairs both labelings group the same way,
  together or apart). This is the judge reliability number. A recheck batch
  isn't resumable (no job file). `.env` is loaded for API credentials.
- `evals/llm_judge/scoring.py` (code only): `Scoring` (`weights` per
  category, `half_life_days`, `tie_margin`, `redundancy_penalty`; unknown
  keys raise) loaded by `load_scoring(path=SCORING_PATH)` from
  `evals/data/scoring.yaml` (weights 4 / 3 / 2 / 1 / -0.5 in category order,
  half-life 5 days, tie margin 0.25, redundancy penalty -0.25).
  `contribution(category, age_days)` = weight x 0.5 ^ (age / half-life) for
  positive weights, age = cutoff - published_at in days; negative weights
  don't decay. `groups(items)` resolves `same_as` transitively (union-find);
  an unlinked item is its own group. `scores(labels, scoring, decay=True) ->
  {config: score}`: per list, the largest contribution among its items in
  each group, summed over groups, plus `redundancy_penalty` (not decayed)
  for each `redundant` item, i.e. each item after the first of its group in
  that list (`redundant(labels) -> {config: count}`); full lists are scored,
  so shared items cancel; every config scores 0 on an identical sample.
  `scored_winner(labels, first, second, scoring)`: the higher-scoring of two
  configs (its name), or `"tie"` when `|difference| <= tie_margin` or their
  lists are the same. `scores(..., decay=False)` scores every item at its
  full weight; `age_days(labels, item)`.
- `evals/llm_judge/report.py` (`python -m evals.llm_judge.report
  evals/data/runs/<name> [--scoring PATH] [--full]`): recomputes the report from
  stored labels alone, with no LLM calls. `report_lines(labels, meta,
  scoring, full=False)`: how many samples were identical across every
  config; each config against the baseline (the first), or with `full`
  every pair (`<name> vs <other>`: wins, losses, ties, identical, then the
  win rate excluding ties with a Wilson CI and sign test; with more than
  three comparisons, a line that about 1 in 20 will show p < 0.05 by
  chance); each config's score over the labeled samples (mean, median,
  middle half by inclusive quartiles, range); and per category how many
  items each config retrieved (summed over samples, shared items counted in
  every list that has them), which shows what each ranker surfaces.
- `evals/llm_judge/review.py`: `Review(cfg, read_key, rng)`, the ABC both
  hand checks share, generic over the unit a check asks about. `run(run_dir,
  n)` refuses a run without a `judge_model`, loads the samples named in
  `meta.json`, and draws, at random, units of labeled (not identical)
  samples not yet reviewed, until the check's file holds `n` (a rerun just
  continues; `q` stops). Each sample is rebuilt once from the recorded
  doc_ids (`rebuild`; its units are skipped if an item is gone from the
  store). Subclasses define `name`, `keys(labels)` (the units of a sample,
  as record keys), `key(record)`, `ask(labels, key, retrieval, title)`,
  `load(store)`, `append(store, record)`. `--config` only supplies
  `news_dir` and `max_summary_chars`. The two checks split what can make an
  outcome wrong: agreement tests the labels item by item, approval tests
  whole decisions.
- `evals/llm_judge/agreement.py` (`python -m evals.llm_judge.agreement
  evals/data/runs/<name> -n 20 [--config path]`): blind, per item. A unit is
  `(gsis_id, doc_id)`, drawn only from items some list lacks (an item in
  every list cancels in scoring, so it can't change a winner).
  `AgreementCheck` shows the item exactly as the judge saw it
  (`pairs.render_items`: the player header and the item, no date, list, or
  label) and you pick its category with `CATEGORY_PICK` (`1`-`5` in
  category order, `q` quit), recorded as `ItemAgreement` in
  `agreement.jsonl`. `summary_lines(records, labels)`: category agreement
  (your pick == the judge's label) with a Wilson CI, and a 5 x 5 table of
  your category vs the judge's.
- `evals/llm_judge/approval.py` (`python -m evals.llm_judge.approval
  evals/data/runs/<name> -n 20 [--scoring PATH] [--config path]`): not blind,
  per player (a unit is the sample). `ApprovalCheck(cfg, ..., scoring=)`
  shows every list in a random order as LIST 1..N (`render_lists`), the
  roster context, then `labels_text(labels, retrieval, order, scoring)`:
  each item (items every list has first, then by the first list that has
  it, newest first) as `[ALL|1,3|...] category, group k, <age> days old,
  <weight> -> <decayed value>: title` plus its reason (groups numbered in
  display order), then one line per list, best first, `LIST 2:
  raw_score=… recency_adjusted=… redundant=…` (totals before and after
  decay, penalty included in both, and the redundant item count), and
  `Best: LIST 2` (every list within `tie_margin` of the top, marked
  `(tied)`). `y` / `n` records `ApprovalJudgment(gsis_id, approved)` in
  `approval.jsonl`; the summary gives the approval rate with a Wilson CI.

## LLM usage

Two LLM touch points, both via `client = get_llm_client(cfg.llm)` then
`client.query(...)`
(`clients/llm_client.py`; the Anthropic implementation uses
`messages.parse()` + a Pydantic model, with no `temperature`). The
prompts and output schemas live in the calling stage modules:
1. `resolution/extract.py` — turns the raw natural-language prompt into an
   `ExtractedRequest` (player mentions **resolved to `gsis_id`s** against the
   season's fantasy roster, week, scoring format), given the current week. The roster (~21k tokens for
   2026) is its own prompt-cached system block. Model: `llm.parser_model`.
   Its output is untrusted until `resolution/validate.py` checks it.
2. `answering/generate.py` — **makes the start/sit decision.** Gets the rendered
   context (request, unresolved mentions, per-player name interpretation,
   roster status, injury report, schedule, matchup, roster context (starters
   and usage), player/team/opponent news, and recent stats) and returns the `Answer` envelope.
   Model: `llm.answer_model`, `max_tokens` 8192 (thinking counts toward it;
   2048 cut answers off once the roster context grew the prompt). The system prompt tells it to say plainly when
   a player's data is missing or failed to load rather than fill the gap, that
   a player on bye in the target week cannot score, that a player marked `Out`
   or on a reserve or PUP list will not play (`Doubtful` unlikely, `Questionable`
   uncertain), that the matchup rank
   shouldn't outweigh a player's own usage and production, and to mention
   unresolved players and any name interpretation it relied on. It also treats
   the news items as the most current information on availability and role,
   cites each item it relies on by id in `cited_doc_ids` (only ids in the
   context; others are dropped after generation), and flags news that conflicts
   with the injury report, favoring whichever is more recent. Team and opponent
   news are context (teammate availability, opposing defenders) that shouldn't
   outweigh the player's own news and production, cited the same way. The
   starter blocks are this season's depth charts and usage, to be trusted over
   its memory of a player's reputation.

## Data Sources

Player/team/NFL data comes from **nflreadpy** (Python port of the R `nflreadr`/nflverse
tooling; loaders return Polars DataFrames). LLM calls go through the
`LLMClient` interface in `clients/llm_client.py`, implemented for the Anthropic
SDK in `clients/anthropic_client.py`.

Full function signatures, config/caching behavior, and accumulated gotchas: see
[API_CONTEXT.md](API_CONTEXT.md). Keep that file current as we learn more about the
library instead of duplicating API detail here.

## Maintaining this file

After the user **confirms** a design decision, before ending the turn:
1. Append a dated one-line entry to the Decision Log.
2. Update or create the affected section so the body reflects current state.
3. If it supersedes a prior decision, mark the old log entry `[superseded]` — don't delete.

Only confirmed decisions, not options under discussion. Don't churn on micro-choices.
The **body is authoritative** (current state); the log is provenance.

## Decision Log

- 2026-07-04 — Build mode for now (the user designs close-to-code, Claude implements to spec);
  project default is Review mode.
- 2026-07-04 — Data source: nflreadpy. API surface tracked in API_CONTEXT.md, not here.
- [superseded] 2026-07-04 — Project structure: `sources/` + `resolution/` subfolders, everything else
  flat. Documented in README.md.
- 2026-07-04 — Added `clients/` subfolder for raw nflreadpy access (both new roster
  access and the existing player-stats call moved in); `sources/`/`resolution/` no
  longer call nflreadpy directly.
- [superseded] 2026-07-04 — Player-name resolution rule: on a multi-team season for one player, use
  the roster row with the latest week <= target week; on a name matching multiple
  distinct players, raise rather than guess.
- 2026-07-04 — Test framework: pytest, in `tests/`. Client calls mocked at the
  `clients/` boundary; no test hits the network.
- 2026-07-08 — Code style: no huge docstrings; ask the user if a function seems to need one.
- 2026-07-10 — `resolve_from_player` (renamed from `resolve_player`) returns a
  `ResolvedContext` directly instead of an intermediate `PlayerMatch`; wired into
  `__main__.py`, replacing the hardcoded player_id/team stand-in.
- 2026-07-11 — Sources no longer compile down to a shared `ContextBlock` LLM-prompt
  text format; each branch exposes its own rich `SourceResult[T]` data type instead.
  `ContextBlock` and `assembler.py` retired.
- [superseded] 2026-07-11 — Added `features/` subfolder: one module per source, turning that
  source's `SourceResult[T]` into named numeric `FeatureVector` contributions;
  `feature_vector.py`'s `merge_features` combines them into one vector per player,
  raising on key collisions rather than silently overwriting.
- [superseded] 2026-07-11 — Final decision layer will be a deterministic model (e.g. a decision
  tree) over the `FeatureVector`, not an LLM. An LLM, if used at all, stays confined
  to a source's `features/` layer (for parsing unstructured input) and never reaches
  the final decision. The decision-tree layer itself is out of scope until a training
  pipeline/labeled data exist.
- [superseded] 2026-07-13 — Added `decision.py` as a placeholder decision layer (`predict_points`/
  `rank_players`) to prove the `sources` → `features` → `feature_vector` → decision
  pipeline shape end to end, using `recent_stats.avg_fantasy_points_ppr` directly
  rather than a trained model. The real trained decision tree is still future work.
- 2026-07-13 — Fixed a leakage bug in `sources/recent_stats.py`: it never bounded
  games by `ctx.week`, so "recent stats as of week W" included games at/after W.
  Now filtered to `week < ctx.week`. Also added a universal `fantasy_points_ppr`
  stat to every game (not position-gated), giving `features/recent_stats.py` a
  `recent_stats.avg_fantasy_points_ppr` feature — the signal `decision.py`'s
  placeholder uses.
- [superseded] 2026-07-17 — Request parsing is a third LLM touch point, distinct from the
  `features/`-confined rule above (see "LLM usage"): `resolution/request_parser.py`
  turns a natural-language prompt into a `ParsedRequest` via
  `clients/anthropic_client.py` (`claude-haiku-4-5`, `temperature=0`, structured
  output via `client.messages.parse()` + a Pydantic model). Only player names are
  required from the prompt; week and scoring format default to `config.CURRENT_WEEK`
  and `"PPR"` when not stated. `config.py` gained `CURRENT_WEEK`, the same
  dev-pin convention as `SEASON`. `__main__.py`'s request is now one
  natural-language string instead of the earlier comma-delimited stand-in.
- 2026-10-19 — The LLM now makes the start/sit call (`answer.py` →
  `clients/anthropic_client.py`'s `generate_answer`). Supersedes the 2026-07-11
  deterministic-model entry. `features/`, `feature_vector.py`, and `decision.py`
  stay as they are but are not on the answer path.
- 2026-10-19 — `config.SEASON`/`CURRENT_WEEK` moved to 2026 / 7.
- 2026-10-19 — Models are configurable: `config.PARSER_MODEL` and
  `config.ANSWER_MODEL`, both defaulting to `"claude-haiku-4-5"`;
  `extract_request` reads `PARSER_MODEL` instead of hardcoding the model.
- [superseded] 2026-10-19 — Answer output is an envelope with a free-form body: `Answer`
  (`answer: str` markdown, LLM picks the format; `cited_doc_ids: list[str]`,
  always empty in v0.5, reserved for the v1 news branch). `temperature=0`.
- 2026-10-19 — The answer context shows fantasy points for the request's scoring
  format, labeled with that format. `sources/recent_stats.py` now also stamps
  standard `fantasy_points`; Half-PPR is derived as `(standard + ppr) / 2`; an
  unrecognized format falls back to showing both, labeled.
- [superseded] 2026-10-19 — Player resolution only considers fantasy roster positions
  (QB/RB/WR/TE/K), so defensive namesakes (e.g. a CLE LB "Justin Jefferson") no
  longer raise `AmbiguousPlayerNameError`. OL, P, LS and defense excluded.
- 2026-10-19 — Deleted the off-path ranking: `features/`, `feature_vector.py`,
  `decision.py`, their tests, and the `FeatureVector` alias. `__main__.py` no
  longer prints a ranking. Supersedes the 2026-07-11 `features/` and 2026-07-13
  `decision.py` entries.
- 2026-10-19 — Repo reorg: all code moved into an `ffassistant/` package (run with
  `python -m ffassistant`, absolute `ffassistant.` imports); `tests/` mirrors the
  package folders; docs stay at the root. Supersedes the 2026-07-04 structure entry.
- 2026-10-19 — Added `sources/schedule.py` (`schedule(ctx) -> SourceResult[ScheduleData]`,
  one `ScheduleWeek` per week 1..`ctx.week`, `opponent=None` = bye) and
  `clients/nflreadpy_client.py`'s `load_schedules`. Looked up by `ctx.team`;
  mid-season trades are a known, unsolved limitation.
- 2026-10-19 — `answer.py` takes `PlayerInputs(ctx, recent_stats, schedule)` per player
  instead of a `(ctx, stats_result)` tuple; `render_context`, `answer`, and
  `__main__.py` updated.
- 2026-10-19 — Answer context merges schedule and stats per week: target-week line
  (`vs`/`@`/`BYE`), then per past week a bye, stats, did-not-play, or
  stats-pending line. Schedule `empty`/`error` renders explicitly and falls back to
  stats-only. Stats `error` with a loaded schedule keeps bye/pending lines and
  shows played weeks as `stats unavailable`. Answer system prompt notes a player
  on bye can't score.
- 2026-10-19 — Kickers render raw stats with no points value plus an explicit
  "fantasy points unavailable for kickers" line, since nflverse `fantasy_points`
  doesn't score kicking.
- 2026-10-19 — `DEBUG=true` (env var or `.env`) makes `__main__.py` print the
  rendered answer context before the answer.
- [superseded] 2026-10-24 — `ResolvedContext` gains `position`, taken from the roster row in
  `resolve_from_player` (exists even for a player with no games yet).
- 2026-10-24 — Added `sources/defense.py` (`defense(ctx) -> SourceResult[DefenseData]`):
  league table of standard/PPR points each defense allowed per game to `ctx.position`,
  from `load_player_stats`, weeks strictly before `ctx.week`. `PlayerInputs` gains
  `defense`; `__main__.py` calls it.
- 2026-10-24 — Answer context gets a matchup line after the target week (opponent's
  points allowed per game to the position, rank with 1 = most allowed, league avg,
  games) plus a small-sample caveat line. Format via `_points_for_format`; an
  unrecognized format renders one combined line (`Standard / PPR` values, ranks,
  and averages). Explicit fallbacks for BYE (no line), schedule failure, defense
  empty/error, opponent missing, and kickers.
- 2026-10-24 — Answer system prompt: the matchup rank is one input among several
  and shouldn't outweigh a player's own usage and production.
- 2026-10-24 — v0.8 request data model: extract (LLM fills `ExtractedRequest`) ->
  validate (deterministic, `ValidatedRequest` or `RequestValidationError`) ->
  answer (runs only on a `ValidatedRequest`).
- 2026-10-24 — Players are resolved by the extraction LLM with the season's
  fantasy roster in context (returns `gsis_id`s), not by string matching. It tries
  hard on nicknames, typos, punctuation, and missing suffixes; null only with no
  real idea. Supersedes the 2026-07-04 name-resolution and 2026-07-17
  request-parsing entries. `player_resolver.py` and `request_parser.py` removed.
- 2026-10-24 — Fantasy roster context: QB/RB/WR/TE/K, one row per `gsis_id`
  (latest week), every status, one `gsis_id | full_name | team | position |
  status` line each, in its own `cache_control` system block. Supersedes the
  2026-10-19 fantasy-positions resolution entry (the filter carries over).
- 2026-10-24 — Partial answers: if some mentions fail validation, answer the valid
  players and state which mentions couldn't be resolved and why (rendered
  `Could not resolve ...` lines; answer prompt told to mention them).
- 2026-10-24 — Validation: week must be 1 to 18 and scoring format one of `PPR`,
  `Half-PPR`, `Standard` (request-level, along with no players and all mentions
  rejected); null/unknown `player_id` rejected per player; duplicate ids dropped
  silently. Defaults: `CURRENT_WEEK`, `DEFAULT_SCORING_FORMAT`.
- 2026-10-24 — Stage split: `resolution/` (models, roster, extract, validate) and
  `answering/` (models, player_context, sources, context, generate). `answering/`
  may import `resolution.models`; `resolution/` never imports `answering/`.
  `contracts.py` and `answer.py` removed; their types moved to the owning stage.
- [superseded] 2026-10-24 — `clients/anthropic_client.py` is raw SDK access only: one generic
  `parse_structured`. Prompts and output schemas moved into `resolution/extract.py`
  and `answering/generate.py`.
- 2026-10-24 — `ResolvedContext` is built in `answering/player_context.py` from a
  `ValidPlayer`: team from the latest roster row at or before the target week,
  `position` from the `ValidPlayer`. Supersedes the earlier 2026-10-24
  `resolve_from_player` position entry.
- 2026-10-24 — Answer context adds an `Interpreted "<mention>" as <name> (<TEAM>
  <POS>)` line when the normalized mention differs from the roster name; the
  "unrecognized format shows both" rendering branches are removed since the
  format is now always valid.
- 2026-10-24 — `DEBUG` is threaded into `answer(validated, debug=...)`, which
  prints the context it built, so sources are never loaded twice for the print.
- 2026-10-24 — Current week comes from nflreadpy's schedule-based
  `get_current_week()` (via `clients/nflreadpy_client.py`), computed once in
  `__main__.py` and passed to `extract` and `validate`. `CURRENT_WEEK` removed from
  `config.py`; `use_date=True` rejected (wrong for 2026). `SEASON` stays pinned.
- 2026-10-24 — `ResolvedContext` gains `roster_status` (same roster row as team);
  the answer context renders a `Roster status: <CODE> (<meaning>)` line for any
  status other than `ACT`.
- 2026-10-24 — Added `answering/sources/injuries.py` (`injuries(ctx) ->
  SourceResult[InjuryData]`) and `clients/nflreadpy_client.py`'s `load_injuries`.
  Both roster status and the injury report are shown, since reserve players drop
  off the report. `PlayerInputs` gains `injuries`.
- 2026-10-24 — Answer context renders one injury line per player after the roster
  status line (skipped on a target-week BYE); answer system prompt says
  Out/reserve/PUP won't play, Doubtful is unlikely, Questionable is uncertain.
- 2026-10-24 — Past-week lines use `vs`/`@` from the schedule's `home` flag; the
  stats-only fallback (schedule failed) keeps `vs`.
- 2026-10-24 — `__main__.py` takes the request from the first command-line
  argument, falling back to `REQUEST`.
- [superseded] 2026-10-24 — `parse_structured` returns a `StructuredResponse[T]` (`parsed`,
  `usage`) instead of the bare parsed model, so callers can see cache usage.
- 2026-10-24 — `DEBUG=true` also prints the resolution stage: `extract(...,
  debug=...)` prints the `ExtractedRequest` and the extract call's cache
  creation/read tokens, and `__main__.py` prints validation's `rejected` list.
- 2026-11-06 — v1.0 news collector: `ingest/` stage (`python -m ffassistant.ingest`)
  polls `config.FEEDS` once per invocation and exits; scheduling is external, so
  no frequency in config. Imports nothing from `resolution/`/`answering/`, and
  they import nothing from it.
- 2026-11-06 — Ingest stores feed title and summary only (no article fetching),
  parsed at poll time, append-only forever, no raw XML snapshots; each item keeps
  its original entry fields in `raw` for re-parsing.
- 2026-11-06 — `ingest/store.py` is the only module touching `items.jsonl`
  (`load_doc_ids`, `append_items`, `iter_items`), so the backend can change
  without touching polling or retrieval.
- 2026-11-06 — Feeds kept: RotoWire NFL and ESPN NFL. ProFootballTalk dropped
  (teaser-only descriptions).
- 2026-11-06 — Dedup is on `doc_id` = sha256[:16] of the normalized URL, except
  feeds with an `ID_KEYS` override (RotoWire's links repeat across items, so its
  key adds the raw date string).
- 2026-11-06 — Per-feed oddities live in `ingest/overrides.py` as two independent
  registries, `DATE_PARSERS` and `ID_KEYS`, not in ad hoc code in `poll.py`.
  RotoWire overrides both: its `2:30:00 PM PST` dates are mis-parsed by feedparser
  (reads 2:30 PM as 02:30 UTC), and its links repeat per player.
- 2026-11-06 — `NEWS_DIR` is resolved against the repo root, not cwd, so cron and
  launchd runs write to the same place regardless of working directory.
- 2026-11-10 — v1.1 minimal news retrieval: per player, stored news items about
  that player, before a cutoff, within a lookback window, newest first, top K,
  rendered into the answer context. Recency-only ranking; no index, embeddings,
  or Chroma (the baseline embeddings get compared against later).
- [superseded] 2026-11-10 — News tagging happens at retrieval time by name-key matching
  (RotoWire: title prefix before `": "` only; other sources: whole words in title
  or summary). No separate index or tagging step.
- 2026-11-10 — Knobs in `config.py`: `NEWS_TOP_K = 5`, `NEWS_LOOKBACK_DAYS = 14`,
  `NEWS_MAX_SUMMARY_CHARS = 500`.
- 2026-11-10 — News cutoff is a correctness rule: `min(now, target-week
  kickoff)`. No news on a target-week BYE; no news when the schedule isn't `ok`
  (`error` or `empty`), rendered as "no safe cutoff". `ScheduleWeek` gains
  `kickoff` (ISO 8601 UTC from Eastern `gameday`/`gametime`).
- [superseded] 2026-11-10 — Dependency rule: `answering/` may import `ingest.store`'s read
  function (`iter_items`) and `ingest.models.NewsItem`; `ingest/` still imports
  nothing from the other stages.
- 2026-11-10 — Citations: the answer LLM cites news ids in `cited_doc_ids`;
  ids not in the rendered context are dropped deterministically. `Answer`
  replaces `cited_doc_ids` with `citations: list[Citation]` (`doc_id`, `title`,
  `published_at`, `url`), a decoupled adapter over the rendered `NewsEntry`s;
  `__main__.py` prints them as a `Sources:` block. Supersedes the 2026-10-19
  "always empty `cited_doc_ids`" part of the answer-envelope entry.
- 2026-11-11 — `parse_structured` replaced by a provider-neutral `LLMClient` ABC
  (`clients/llm_client.py`) with `generate_structured`, obtained via
  `get_llm_client()` from `config.LLM_PROVIDER` (`"anthropic"`).
  `AnthropicClient` in `clients/anthropic_client.py` implements it. Supersedes
  the 2026-10-24 `parse_structured` entries.
- 2026-11-11 — The interface uses neutral types: `SystemBlock(text, cache)`
  instead of Anthropic block dicts, and `TokenUsage` (input/output/cache-write/
  cache-read counts) instead of the SDK's `Usage`; the Anthropic implementation
  translates both ways. Extract's debug cache line now prints
  `cache_write_tokens` / `cache_read_tokens`.
- 2026-11-16 — v1.2: news items are tagged at ingest with the players and teams
  they mention, and the answer context carries the player's own news plus news
  about the player's team and the target-week opponent. Supersedes the
  2026-11-10 retrieval-time tagging entry; player news now comes from tags only.
- 2026-11-16 — Tagger is a deterministic gazetteer (roster name keys and team
  name / nickname / unique-city aliases), no LLM. Every rostered position is
  included, so opposing defenders are tagged. A name clash tags every match.
- 2026-11-16 — Tags live in a separate, rebuildable `data/news/tags.jsonl`
  (`NewsTags`: `doc_id`, `player_ids`, `teams`); `items.jsonl` stays raw and
  append-only. `poll` runs a catch-up after appending; `python -m
  ffassistant.ingest.index --rebuild` re-tags everything.
- 2026-11-16 — Team / opponent news is anything tagged with that team,
  including items about its players (a player tag implies their team).
- 2026-11-16 — Separate caps per bucket (`NEWS_TOP_K` 5 player,
  `NEWS_TEAM_TOP_K` 3, `NEWS_OPPONENT_TOP_K` 3); an item appears once, in the
  first bucket it qualifies for, in priority order player > team > opponent.
- 2026-11-16 — Dependency rule: `answering/` may import `ingest.store`'s read
  functions (`iter_items`, `iter_tags`) and `ingest.models.NewsItem` /
  `NewsTags`. Supersedes the 2026-11-10 dependency entry.
- 2026-11-16 — Code style: utility modules and their public API get very short
  docstrings (1 line preferably, 2 at most); still no huge docstrings.
- 2026-11-16 — Team aliases match case-sensitively (`Bills`, not `bills`) so
  ordinary words don't tag teams; player names still match in any case.
- 2026-11-16 — Shared names: tag only the players whose team the item names (a
  team alias in title or summary), falling back to tagging every match. For
  RotoWire, summary team names are used only for this tie-break, never as tags.
  Refines the 2026-11-16 "a name clash tags every match" rule, which is now the
  fallback.
- 2026-11-17 — v1.3: the team and opponent buckets are ranked by BM25
  relevance to a per-bucket query template instead of pure recency, behind
  `config.NEWS_RANKER` (`"bm25"` default, `"recency"` kept for comparison).
  Finding: newest-K let low-relevance items crowd out important ones.
- 2026-11-17 — Team scoping is the only filter; relevance within a bucket
  comes from the query templates (`NEWS_QUERY_TEAM`, `NEWS_QUERY_OPPONENT`,
  `NEWS_POSITION_WORDS`), not position rules.
- 2026-11-17 — BM25 before dense retrieval. `bm25s==0.3.16` with its English
  stopwords and no stemmer. Index over every tagged item in the window (all
  teams); zero scores dropped; ties go to the newer item; the selected items
  render newest first. `NewsEntry` gains `score`, not rendered.
- 2026-11-17 — The player's own bucket stays recency-only.
- 2026-11-17 — `DEBUG=true` prints a `--- News ranking ---` block per player
  (ranker, filled-in query, each selected item's score, date, title).
- 2026-11-17 — The injury line is skipped for `RES` and `PUP` roster statuses:
  the roster status line already says the player is unavailable, and reserve
  players drop off the report, so "Not on the Week N injury report" read as
  healthy. Other non-ACT statuses keep the injury line.
- 2026-11-17 — Each ingest run starts its output with `[<fetched_at>]` (ISO
  8601 UTC) so `data/ingest.log` shows when each run happened.
- 2026-11-17 — BM25 now stems documents and queries with PyStemmer's English
  stemmer (`PyStemmer==3.1.0`), so `injury` matches `injuries`. Supersedes the
  "no stemmer" part of the 2026-11-17 BM25 entry.
- [superseded] 2026-11-17 — Rankers are index-once: `RANKERS[name](corpus)` returns a scorer
  that takes `(query, candidates)`, so `news` builds the BM25 index once and
  scores both the team and opponent queries against it.
- [superseded] 2026-11-17 — Rankers are a `Ranker` ABC (`RecencyRanker`, `BM25Ranker`)
  constructed over the corpus with a `rank(query, candidates)` method, instead
  of a function returning a scorer closure; `RANKERS` maps names to classes.
  Supersedes the scorer-callable entry; the index is still built once per call.
- 2026-11-17 — `AnthropicClient` no longer sends `temperature=0`: Claude Haiku
  5.5 (now `PARSER_MODEL` / `ANSWER_MODEL`) rejects it with a 400, and newer
  API versions reject sampling parameters on every model.
- 2026-11-17 — Config moved from `config.py` constants to `config.yaml` at the
  repo root, loaded by `load_config()` into a typed, frozen Pydantic `Config`
  with `llm`, `ingest`, and `news` sections (`season`,
  `default_scoring_format`, and `news_dir` top level, since both ingest and
  answering read the news files). Unknown or missing keys raise. `PyYAML==6.0.3`.
- 2026-11-17 — Config is loaded once per entry point and threaded down; no
  global access. Entry points and stage functions take the whole `Config`;
  plumbing outside the stages and small helpers take the narrowest piece
  (`get_llm_client(cfg.llm)`, `store` functions take `news_dir`). Tests build
  variants with `model_copy` instead of monkeypatching constants.
- 2026-11-17 — Every entry point (`python -m ffassistant`, `ffassistant.ingest`,
  `ffassistant.ingest.index`) takes `--config path` (default: the repo-root
  `config.yaml`); `__main__.py` parses its arguments with argparse.
- [superseded: variant configs are now override files] 2026-11-17 — Blind A/B eval tooling in a top-level `evals/` package (imports
  `ffassistant`, never imported by it). `evals.generate` builds a seeded prompt
  set without an LLM: `ACT` players on teams playing that week (no byes),
  weighted by PPR points per game before a fixed week, squared, with a
  `--min-ppg` floor (default 5.0) below which players are dropped, templates `X or Y?` (any positions) / `Should I start X?` / `How
  is X gonna do?`. `evals.compare` runs two full config files (`-a` / `-b`)
  per player and asks for blind left / right / tie judgments with the arrow
  keys; identical retrievals auto-tie; judgments append to a resumable JSONL.
- 2026-11-17 — `evals.generate` samples players, not prompt text: retrieval
  never sees the question, and answer-level eval is too noisy to be worth
  keeping text for. `n` distinct players per week (`EvalSample`), weighted
  without replacement; `Judgment` keys on `sample_id`. Supersedes the prompt
  templates in the earlier evals entry.
- 2026-11-17 — Eval runs are frozen and inspectable: each `EvalSample` stores
  its generation time `as_of`, used as both the news cutoff's `now` and a new
  optional `news(..., fetched_before=)` filter on `fetched_at`; each
  `Judgment` stores the cutoff and both sides' selected doc_ids per bucket.
- 2026-11-17 — `evals.compare` reports A's win rate excluding ties with a
  Wilson 95% interval and a two-sided exact sign test p-value.
- 2026-11-17 — `LLMClient.generate_structured` renamed `query`; added
  `query_many` (concurrent) and `query_batch` (provider batch API, Message
  Batches for Anthropic, resumable via a job file), both returning
  `QueryError` per failed request instead of raising. `query` raises when the
  reply has no parsed output.
- 2026-11-17 — `load_config(path, overrides)` deep-merges override files over a
  base config. The eval tools take a base `--config` and `-a` / `-b`
  overrides; `evals/configs/*.yaml` are overrides now, not full copies.
  `llm.judge_model` added (`claude-haiku-5-5`).
- [superseded] 2026-11-17 — LLM-as-judge (`evals.llm_judge`): each non-identical pair is
  judged as two separate requests with the sides swapped, `reason` (at most
  two sentences) + `choice` (left / right / tie), batch by default or
  `--sync`. Orders that disagree are `inconsistent`, counted as ties; the
  inconsistency rate is reported with a Wilson CI. Errored pairs are retried
  on rerun.
- 2026-11-17 — Agreement check (`evals.agreement`): the user blind-judges a random
  `n` of the LLM-judged pairs, rebuilt from the recorded doc_ids (no configs,
  no seed; reruns continue toward `n`), and gets the agreement rate with a
  Wilson CI and a human x LLM table.
- 2026-11-17 — `LLMClient.query` takes a `QueryRequest`, the same request type
  `query_many` / `query_batch` take, instead of five keyword arguments.
- 2026-11-17 — Eval records trimmed to what isn't derivable: no sample `id`
  (`gsis_id` keys judgments), no stored `winner` / `human` / `agree` (computed
  with `winner(choice, first)`), no per-judgment config labels. Sides are
  `first` / `second` (shown stacked, not left / right), in the records, the
  rendered pair, the rubric, and the judge's schema; ← / → still pick first /
  second.
- 2026-11-17 — Each eval run is a directory (`-o`): `meta.json` (`RunMeta`:
  `a_config`, `b_config`, `judge_model`) written once and checked on rerun,
  `judgments.jsonl`, and for LLM runs `batch_id` and `agreement.jsonl`
  (`evals.agreement` takes the run directory). Terminal UI split into
  `evals/tui.py`, run storage into `evals/run_dirs.py`.
- 2026-11-17 — Eval is decoupled from news buckets: each side is one flat
  list of doc_ids (buckets concatenated in retrieved order, no headings), for
  both what's recorded and what a judge sees. A news error skips the sample.
- [superseded: LLM runs store labels] 2026-11-17 — Judgments are just outcomes: `Judgment` = `gsis_id`, `cutoff`,
  `a`, `b`, `winner` (a / b / tie; identical = `a == b`, recorded as a tie);
  `LLMJudgment(Judgment)` adds only `reason`, one record per pair (the agreed
  winner, or tie with reason "inconsistent"; failed pairs aren't written);
  `AgreementJudgment` = `gsis_id`, `human`, `llm`. `first` / `choice` /
  `orders` / `verdict` / `Retrieved` removed. `RunMeta` gains `samples`.
- 2026-11-17 — `evals/run_store.py` (was `run_dirs.py`) owns all eval file
  paths behind `RunStore` (create / open, meta, samples, judgments,
  agreements, batch_file) and `load_samples` / `write_samples`; tools never
  name files. Shared CLI config handling moved to `evals/cli.py` and
  `win_rate_line` to `stats.py`, so no tool imports another.
- 2026-11-17 — `news_cutoff` and `target_week` (was `generate._target_week`)
  moved from `answering/generate.py` to `answering/sources/schedule.py`, so
  eval no longer imports the answer stage's entry module.
- [superseded] 2026-11-28 — Judge rubric: recency is only a tie-breaker between items that
  say the same thing, not a standing preference, so it doesn't favor the
  recency config by instruction.
- [superseded] 2026-11-28 — Inconsistent LLM judgments keep both orders' verdicts
  (`a_first` / `b_first`: `winner`, `reason`) so judge failures can be
  audited; consistent pairs still store one winner and reason.
- 2026-11-28 — Batch resume is guarded: the job file stores a fingerprint of
  the submitted requests next to the batch id, and resuming with different
  requests (e.g. a regenerated samples file at the same path) is refused
  instead of attaching results to the wrong pairs.
- [superseded] 2026-11-28 — Judge rubric: recency is a real but secondary criterion after
  relevance. A somewhat relevant recent item beats a highly relevant stale
  one; a recent irrelevant item never beats an older relevant one. Supersedes
  the tie-breaker-only entry.
- 2026-11-28 — Judges see only the difference between the lists: shared items
  once under IN BOTH LISTS, then each list's unique items, in all three tools
  (the rubric explains the layout). LLM runs from before this judged full
  lists, so start a new run directory.
- [superseded: approval now grades item labels] 2026-11-28 — `evals/llm_judge/` is a package: judging (`python -m
  evals.llm_judge`) plus two hand checks on a judged run sharing a `Review`
  base, `evals.llm_judge.agreement` (blind pick vs the LLM's) and the new
  `evals.llm_judge.approval` (see the pair, the judge's pick and reason; `y`
  / `n` acceptable; inconsistent pairs show both orders' reasons in one
  displayed order, each labeled with which list the judge saw first).
- 2026-11-28 — `evals/tui.py` is judging-agnostic: `ask(title, body, Prompt)`
  plus `read_key`, with no `evals` imports. Key specs live with their choices
  (`pairs.PICK`, `approval.APPROVE`); callers render the body themselves.
- 2026-11-29 — News storage moved from JSONL to SQLite (`data/news/news.db`):
  `items` plus a `tags` table of `(doc_id, kind, value)` rows and a `tagged`
  flag on items. `NewsStore` is the only access, exposing general composable
  queries (`items(...)` filters, `tags`, `add_items`, `set_tags`,
  `replace_tags`) rather than call-site methods; SQL does the filtering and
  bucketing joins that callers used to do by scanning. `poll` dedupes via
  INSERT OR IGNORE (no `load_doc_ids`), `index` catch-up queries
  `tagged=False`, `news()` builds buckets with player / team filters, evals
  look items up by id. Old data migrated with `ingest.migrate` (items
  imported, tags regenerated by a rebuild).
- 2026-11-29 — Debug output is the `--debug` flag on `python -m ffassistant`,
  not the `DEBUG` env var. Supersedes the env-var parts of the earlier
  `DEBUG` entries.
- 2026-11-29 — Rankers are one module each in `answering/ranking/`
  (`base.py`, `recency.py`, `bm25.py`), exported from the package; `news()`
  builds the one `news.ranker` names with a `match`. No registry or factory;
  replaces `RANKERS`.
- 2026-11-29 — Dense ranker (`news.ranker: dense`): local fastembed
  (`BAAI/bge-small-en-v1.5`, pinned `fastembed==0.9.1`, no torch). Items
  are embedded at index time into a new `embeddings` table keyed by
  `(doc_id, model)`; the ranker does cosine similarity in numpy over the
  stored vectors (no sqlite-vec), with its own sentence-style query
  templates. The RotoWire boilerplate strip moved to `NewsItem.body` so
  ingest and answering share it. `evals/configs/dense.yaml` compares it.
- 2026-11-30 — LLM judge labels items instead of picking a side: one call per
  non-identical pair over the deduped, seeded-shuffled union of both sides,
  without dates or side markers; each item gets one of five categories
  (`player_role`, `own_offense`, `opponent_defense`, `game_context`,
  `unrelated`), a `same_as` link, and a one-sentence reason. Finding: the
  pairwise judge flipped on 30% of swapped pairs, tied near-junk lists that
  differed by one relevant item, and had no exchange rate between relevance
  and recency. Supersedes the 2026-11-17 two-order LLM-as-judge entry and the
  2026-11-28 recency-rubric and both-orders-verdicts entries.
- 2026-11-30 — Winners are computed in code from stored labels plus
  `evals/scoring.yaml`: category weight x 0.5 ^ (age / half-life) for
  positive weights (negative don't decay), one credit per `same_as` group per
  side (its largest), full sides scored so shared items cancel, tie within
  `tie_margin`. Labels (with each item's `published_at`) are stored
  (`labels.jsonl`), never winners, so
  `python -m evals.llm_judge.report RUN --scoring PATH` rescores without
  LLM calls.
- 2026-11-30 — Invalid judge output (missing, repeated, or unknown ids, bad
  `same_as`) is treated like a failed call: not written, retried next run.
- 2026-11-30 — `RunMeta.rubric_version` (hash of rubric and categories);
  resuming under another rubric is refused.
- 2026-11-30 — `--recheck N` re-labels N labeled pairs with a fresh shuffle
  and reports category and grouping agreement, replacing the inconsistency
  rate as the judge reliability number.
- [superseded] 2026-11-30 — Agreement check compares your blind pick with the computed
  winner under the scoring file (`AgreementJudgment` drops `llm`); approval
  shows each item's category, group, and reason plus the scores, with a
  random config first.
- 2026-11-30 — The hand checks split by what can make an outcome wrong.
  Agreement is blind and per item: you pick the category of one item at a
  time, shown as the judge saw it, drawn only from items in just one list;
  it reports category agreement and a you x judge table (`ItemAgreement`
  replaces `AgreementJudgment`). Approval is per player and not blind: the
  pair, each item's label, group, age, and weight before and after decay,
  then each list's `raw_score` and `recency_adjusted` total and one decision.
  Supersedes the earlier 2026-11-30 agreement / approval entry.
- 2026-11-30 — A root `Makefile` runs an end-to-end LLM eval (`make eval
  WEEK=W A=… B=…`: samples once, labels, report, recheck) plus `report`,
  `agreement`, and `approval` targets on the same run directory.
- 2026-11-30 — Downloaded embedding models are cached in the repo's
  gitignored `.cache/fastembed` (`news.embedding_cache_dir`, resolved
  against the repo root), not fastembed's default under the system temp
  folder, which macOS can clear and launchd may not share. Kept out of
  `data/`, which holds data that can't be re-downloaded.
- 2026-11-30 — Capping a ranked bucket is `Ranker.top_k(query, candidates,
  k)` on the base class (the first k of `rank`), not a slice in `news.py`.
- 2026-11-30 — The player bucket is capped through `RecencyRanker.top_k`
  too (same newest-first behavior, now with timestamp scores), so all three
  buckets go through a ranker. Rankers only implement a per-query
  `score(query, candidates)` (per-item scoring would repeat BM25's corpus pass
  and dense's query embedding per candidate); `Ranker.top_k(query,
  candidates, k)` sorts and caps, with `k < 0` meaning all. `rank` and
  `ordered` are gone.
- 2026-11-30 — README.md is a usage guide only (setup, asking a question,
  running and scheduling the collector, choosing a ranker, running evals,
  tests). Structure and design live in CLAUDE.md's Current edge, which
  already covered everything the README's structure section said; no
  separate design doc.
- 2026-11-30 — Redundant sources are penalized: each item that repeats a
  `same_as` group already in its own list adds `redundancy_penalty` (-0.25,
  not decayed) to that list's score, on top of the group counting once.
  Approval shows each list's `redundant=` count.
- 2026-11-30 — Roster context grounds the answer and the judge in this
  season, since the LLMs' training data misjudges breakouts and fading
  veterans: the player's offense starters (QB1, RB1-2, WR1-3, TE1, the
  offensive line with snap share only, the player left out) and the opponent's base defense starters plus the nickel
  back, from the last depth chart before the news cutoff, each with this
  week's injury designation and season plus last-3-games usage (offense:
  points per game, target share and targets, carries, snaps; defense: snaps,
  sacks, QB hits, INT, PD). Snap counts join to gsis_id through the
  `load_players` crosswalk, not names. The player's own stat lines gain
  target share and snap share plus a season summary line. The judge's input
  and the approval view show the same block; the rubric says to trust it
  over memory (new `rubric_version`). Injury designations can leak into
  frozen evals, as they already did.
- 2026-12-02 — Query templates fill `{team}` / `{opponent}` with the full
  name plus abbreviation (`Cincinnati Bengals (CIN)`) instead of the bare
  abbreviation, so BM25 and dense queries match news that says "Bengals" or
  "Cincinnati". Names come from `load_teams` via `team_names()`, passed into
  `news_query` explicitly.
- 2026-12-02 — Query templates rewritten in the news's own vocabulary:
  RotoWire reports practice participation and status ("limited
  participant", "non-participant", "ruled out") and almost never names a
  position (0% of its items name a defensive position, 5% an offensive
  one), so BM25 queries lead with those words, the team query names the
  offensive teammates that affect a player, the opponent query the defensive
  units, and the dense templates ask for an update about a team's offensive
  player / opponent's defensive player.
- 2026-12-02 — Ranking text always carries the tagged players' position
  terms (an `enrich_positions` flag and separate `+positions` vectors for
  side-by-side evals were tried, then dropped for always-on): BM25 appends
  them when building the corpus, and dense vectors are embedded with them.
  The tagger records the tagged players' roster positions as `position` tag rows
  (from the gazetteer's roster), `NewsTags.position_text` maps them to words
  (a constant in `ingest/models.py`, not config), and both rankers read
  them from the stored tags; existing data needs `index --rebuild`.
  Live check: helps dense
  opponent picks (CHI: a CB update replaced a duplicate TE item); no change
  for BM25 where the opponent's window has almost no defender news (CLE: 1
  of 32 items), since BM25 can lift matches but not demote offense items.
- 2026-12-02 — `position_words` and the `{position_words}` placeholder are
  gone: the team templates list every offensive position (and passing,
  receiving, rushing) for every player, since a QB's injury matters to an RB
  too, and the per-position words only repeated what the templates already
  said.
- 2026-12-02 — A hybrid ranker fuses BM25, dense, and recency for the team
  and opponent buckets, since the evals showed each strong somewhere
  different (dense on teammate news, game context, and low noise; BM25 on
  opposing-defense news; recency on freshness).
- 2026-12-02 — Fusion is reciprocal rank fusion (ranks, not scores, so no
  scale matching); a candidate a ranker leaves out gets nothing from it, no
  penalty.
- 2026-12-02 — `news.ranker` is either one ranker's name or a dict of ranker
  name -> weight; a dict fuses those rankers (the dict is the list: leave
  one out to exclude it, and only listed rankers are built). `news.rrf_k`
  (60) is a regular setting. Weights start equal; tuning comes from the
  eval. Chosen over a separate `hybrid` section, which needed an optional
  section, a presence check, and a merge special case for its weights.
- 2026-12-02 — The player bucket stays recency-only under hybrid, as under
  every ranker.
- 2026-12-02 — Hybrid has no code path of its own: a query is a `Query`
  struct (bucket, player, team and opponent labels), each ranker fills its
  own templates from `NewsConfig` (BM25 the keyword pair, dense the sentence
  pair), and `HybridRanker` is composed from a list of `(ranker, weight)`
  and built once per request like any other. Replaces `news_query` and its
  template `kind`.
- 2026-12-02 — Rankers log their own debug detail (the query text they
  filled; hybrid's per-part ranks for what it kept) to the `ffassistant`
  logger, which `--debug` sends to stdout, instead of threading queries and
  ranks back through the news result. Rank positions stay hybrid-only
  (`HybridRanker.ranks`), not on the base `Ranker`.
- 2026-12-02 — Override files replace a `news.ranker` dict whole instead of
  merging into it (every other section still merges), so a stacked override
  can fuse a subset. `evals/configs/hybrid.yaml` holds the equal-weight
  three-ranker dict; `config.yaml` stays on `bm25`.
- 2026-12-05 — An LLM eval is a stored spec (`evals/specs/<name>.yaml`: week,
  draw, recheck, and named configs as override files or inline overrides,
  the first the baseline), run with `python -m evals.llm_judge <spec>` or
  `make eval SPEC=<name>`; the run lives in `evals/runs/<name>` with its
  samples drawn once. Replaces the LLM judge's `-a` / `-b` / `-o` and the
  Makefile's `WEEK` / `A` / `B` variables; the human `compare` keeps `-a` /
  `-b`.
- 2026-12-05 — Any number of configs per LLM run: one labeling call per
  player over the union of every config's list, per-config scores,
  pairwise winners from them. `RunMeta.configs` stores each config's
  override data, so an edited override file can't silently resume a run.
- 2026-12-05 — The report compares each config with the first (baseline) by
  default, every pair with `--full` (with a multiple-comparisons warning
  past three), and always shows each config's score distribution (mean,
  median, middle half, range).
- 2026-12-05 — Approval shows all N lists (LIST 1..N, random order) with
  per-list totals and the best list; agreement draws items some list lacks.
- 2026-12-05 — `evals/` splits code from data: shared modules move to
  `evals/core/` (imports become `evals.core.<module>`), and configs, specs,
  `scoring.yaml`, and runs move to `evals/data/`. Commands are unchanged.
- 2026-12-07 — `config.yaml` fuses `bm25`, `dense`, and `recency` at weight 1
  for the answer path. Tests pin `news.ranker` to `bm25` in `tests/helpers.CFG`
  instead of reading whichever ranker `config.yaml` uses, and config / CLI tests
  no longer assume a particular ranker.
- 2026-12-07 — Each poll appends a `PollRecord` to `data/news/ingest.jsonl`,
  the one poll log and record (a JSONL file, not a table: nothing queries
  it but a coverage view). Schedulers send stdout to `/dev/null` by default
  (overridable to keep the readable lines) and stderr to `data/ingest.err`.
  The old `ingest.log` runs were converted once.
- 2026-12-07 — `python -m evals.coverage` shows, as a terminal day x hour
  grid, which polls ran in an eval week's news window (week default current,
  `--days` default 14, cutoff = min(now, each game's kickoff)) and where a
  feed's items were all new, i.e. news was likely lost while the machine
  slept. Lives in `evals/` since it needs the schedule's kickoffs
  (`schedule._kickoff` made public as `kickoff`).
- 2026-12-07 — The coverage window defaults to `news.lookback_days`, so it
  matches what the answer reads and follows the config; `--days` overrides it.
