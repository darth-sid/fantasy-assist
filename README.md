# Fantasy Football Start/Sit RAG Assistant

Purpose: learn RAG by building a start/sit decision tool.

## Project Structure

A separate collector, `ingest/` (stage 0), polls NFL news RSS feeds and stores
the items; the answering stage reads them back as news context. The collector
imports nothing from the request-time stages below.

The request pipeline has two stages with one handoff type, `ValidatedRequest`:

1. **Resolution** (`resolution/`) — a natural-language request → an LLM
   extracts an `ExtractedRequest` (player mentions resolved to `gsis_id`s
   against the season's fantasy roster, week, scoring format) → deterministic
   validation turns it into a `ValidatedRequest`, or rejects the request with
   specific errors.
2. **Answering** (`answering/`) — each valid player becomes a `ResolvedContext`
   → `sources/` fetch structured data → the data is rendered into a text context
   → an LLM writes the answer, including the start/sit call.

`answering/` may import `resolution.models` (the handoff type) and the news
store's read side (`ingest.store.NewsStore` queries, `ingest.models.NewsItem`);
`resolution/` never imports from `answering/`.

All code lives in the `ffassistant/` package:

- `ingest/` — stage 0, feeds → stored, tagged news items. `poll.py` polls every
  feed in the config's `ingest.feeds` once, appends new items, and tags them; `gazetteer.py`
  builds the player and team name lookups from the season's roster and team
  list; `tag.py` tags an item with the players (gsis_ids) and teams it
  mentions; `index.py` tags untagged items, or re-tags everything with
  `--rebuild`; `store.py` is the only code that touches the news database
  (`data/news/news.db`, SQLite: an `items` table and a `tags` table), through
  `NewsStore`; `migrate.py` imports the old JSONL history once; `models.py`
  has `NewsItem` and `NewsTags`;
  `overrides.py` holds per-feed date-parsing and id-key overrides (see
  CLAUDE.md § Stage 0).
- `resolution/` — stage 1, prompt → `ValidatedRequest`.
  - `models.py` — `ExtractedRequest` / `ExtractedPlayer` (the LLM's output
    schema), `ValidatedRequest` / `ValidPlayer` / `RejectedMention`, and
    `RequestValidationError`.
  - `roster.py` — the season's fantasy roster (QB/RB/WR/TE/K, every status,
    one entry per `gsis_id`), rendered as LLM context and used as the
    `gsis_id` lookup for validation.
  - `extract.py` — the LLM call that fills `ExtractedRequest`, with the roster
    in a prompt-cached system block (see CLAUDE.md § LLM usage).
  - `validate.py` — `ExtractedRequest` → `ValidatedRequest`. Request-level
    problems (no players, week outside 1–18, unknown scoring format, every
    mention rejected) raise; unresolvable mentions are collected as
    `rejected` and the rest are still answered.
- `answering/` — stage 2, `ValidatedRequest` → `Answer`.
  - `models.py` — `ResolvedContext`, `SourceResult[T]`, `PlayerInputs`,
    `Answer`.
  - `player_context.py` — a `ValidPlayer` + the request's season, week, and
    format → `ResolvedContext`, with the team as of the target week.
  - `sources/` — retrieval branches with the
    `(ctx: ResolvedContext) -> SourceResult[T]` contract. One module per data
    source, each defining its own rich, source-specific data type as the `T` —
    branches are not forced into a shared output shape beyond the
    `SourceResult` envelope (`source`, `status`, `as_of`, `data`, `error`).
    `recent_stats.py` (`RecentStatsData`) has the player's per-game stats
    before the target week; `schedule.py` (`ScheduleData`) has the player's
    team's opponent, home/away, and played status for each week through the
    target week, with `None` opponent meaning bye; `defense.py` (`DefenseData`)
    has the league table of fantasy points each defense allowed per game to
    the player's position before the target week; `injuries.py`
    (`InjuryData`) has the player's injury report entry for the target week,
    or whether the team's report isn't out yet; `news.py` (`NewsData`) has the
    most recent stored news tagged with the player, the player's team, and
    the target-week opponent (three buckets, each item in only one),
    published before a cutoff (now, or the target-week kickoff if that has
    passed) within a lookback window. The player's own news is newest first;
    team and opponent news are ranked by the config's `news.ranker` (BM25 by
    default) against the query templates in `config.yaml`.
  - `context.py` — `render_context` turns the `ValidatedRequest` and each
    player's `PlayerInputs` into a text context: the request header, a line per
    unresolved mention, then per player an "Interpreted as" line when the
    mention differs from the roster name, the roster status when it isn't
    active (e.g. reserve list), the target week's injury report designation,
    the target week's opponent or bye,
    the opponent's points allowed to the player's position with a league rank,
    the player's, team's, and opponent's recent news items (each tagged with
    its `doc_id`),
    and one line per past week merging schedule and stats. Empty and errored
    results render as explicit lines, so no player silently drops out.
  - `ranking.py` — the news rankers (`recency`, `bm25`) behind the config's
    `news.ranker`, used by `sources/news.py` for team and opponent news.
  - `generate.py` — `answer(validated)`, the stage entry point: gathers each
    player's inputs, renders the context, and has the LLM return an `Answer`
    (`answer` markdown, `citations`). The LLM cites the news ids it relied on;
    ids not in the context are dropped.
- `clients/` — raw third-party access, so the stages never have to know how a
  dependency is actually called. `nflreadpy_client.py` (nflreadpy),
  `rss_client.py` (feed HTTP), and `llm_client.py`, a provider-neutral `LLMClient`
  interface with one structured-output call (`query`, plus `query_many` / `query_batch` for many at once), picked by
  the config's `llm.provider` via `get_llm_client()` and implemented for Anthropic in
  `anthropic_client.py`. Prompts and output schemas live in the stages.
- `config.py` — the typed `Config` (sections `llm`, `ingest`, `news`) and
  `load_config()`, which reads and validates `config.yaml` at the repo root:
  the dev-time `season` pin (the current week comes from the schedule at run
  time), `default_scoring_format`, `news_dir`, the LLM provider and models,
  the feeds, and the news retrieval knobs. Each entry point loads it once and
  passes it down.
- `__main__.py` — orchestration only: a natural-language request (the first
  command-line argument, or the hardcoded `REQUEST`) → extract → validate →
  answer, followed by a `Sources:` list of cited news items when there are any.
  A rejected request prints its errors and exits non-zero.

`tests/` is a pytest suite mirroring the package folders (`tests/resolution/`,
`tests/answering/`, `tests/answering/sources/`). Client calls are mocked at the `clients/` boundary —
no test hits the network.

Run tests with `pytest` from the repo root. Run the pipeline from the repo root
with `python -m ffassistant "Lamb or Jefferson this week?"` (no argument falls
back to the hardcoded `REQUEST`; `--config path/to/other.yaml` runs with a
different config file instead of `config.yaml`, and the collector commands
take the same flag; `--debug` prints the resolution stage,
prompt-cache usage, the news ranking, and the answer context). It needs Anthropic API credentials:
`ANTHROPIC_API_KEY` in a `.env` at the repo root (loaded by `__main__.py`), in the
environment, or an `ant auth login` profile.

### Switching the news ranker

Team and opponent news are ranked by `news.ranker` in `config.yaml`:
`bm25` (default) ranks by relevance to `news.query_team` /
`news.query_opponent`, `recency` takes the newest items, the pre-v1.3
behavior, and `dense` ranks by embedding similarity to
`news.query_team_dense` / `news.query_opponent_dense`. Dense needs item
embeddings, which `python -m ffassistant.ingest.index` computes (the
collector does it for new items; the first run downloads a ~70 MB local
model into the gitignored `.cache/fastembed`). Compare them blind with `evals/configs/dense.yaml`. Edit the value and rerun with `--debug` to compare: the `---
News ranking ---` block shows which items each ranker picked and their scores.
The player's own news is always newest first.

## Comparing configs blind

`evals/` holds offline evaluation tools. To compare how two configs retrieve
news, sample a set of players for a week, then judge the two configs' results
side by side without knowing which is which:

```bash
python -m evals.generate --week 11 -n 30 --seed 1 -o evals/runs/w11.jsonl  # 30 players, weighted toward productive ones
python -m evals.compare evals/runs/w11.jsonl -a evals/configs/bm25.yaml -b evals/configs/recency.yaml -o evals/runs/w11-bm25-vs-recency
```

For each player you see two flat lists of news, FIRST and SECOND, and press ← for
first or → for second, ↑ or ↓ for a tie, `q` to stop. Rerun the same command to pick up where you
left off: each sample set is frozen at the time it was generated, so news
collected later never changes what you judge. The tally at the end gives the
win counts and the win rate excluding ties with a 95% interval and a sign test
p-value; each judgment line also records the doc_ids both sides showed.

`-a` and `-b` are override files merged over the base config (`--config`,
default `config.yaml`): `evals/configs/bm25.yaml` is just `news: {ranker:
bm25}`. To test a new variant, write a small override with only what you
change. Each `-o` is a run directory: `meta.json` records what it compares
(once), `judgments.jsonl` the judgments. `evals/runs/` is gitignored.

### Letting an LLM judge

The `Makefile` runs the whole thing end to end (samples, labels, report,
recheck) for two configs in `evals/configs/`:

```bash
make eval WEEK=12 A=bm25 B=recency   # N=30 SEED=0 RECHECK=5 SYNC=1 optional
make report WEEK=12 SCORING=my.yaml  # rescore the same run, no LLM calls
make agreement WEEK=12               # hand checks; CHECK_N=20
make approval WEEK=12
```

Samples go to `evals/runs/w<week>-n<n>-seed<seed>.jsonl` (made once and
reused) and the run to `evals/runs/w<week>-n<n>-seed<seed>-<A>-vs-<B>`. Or
run the steps yourself:

```bash
python -m evals.llm_judge evals/runs/w11.jsonl -a evals/configs/bm25.yaml -b evals/configs/recency.yaml -o evals/runs/w11-llm
python -m evals.llm_judge.report evals/runs/w11-llm --scoring my-weights.yaml  # rescore, no LLM calls
python -m evals.llm_judge evals/runs/w11.jsonl -a ... -b ... -o evals/runs/w11-llm --recheck 10  # judge reliability
python -m evals.llm_judge.agreement evals/runs/w11-llm -n 20  # optional: blind, label items yourself
python -m evals.llm_judge.approval evals/runs/w11-llm -n 20   # optional: is the whole decision right?
```

The LLM doesn't pick a side. For each pair, `llm.judge_model` gets every item
from both lists once, shuffled, with no dates and no hint of which list it
came from, and labels each one: `player_role`, `own_offense`,
`opponent_defense`, `game_context`, or `unrelated`, plus which earlier item
it repeats, if any. Code then scores each list from those labels with the
weights, recency half-life, and tie margin in `evals/scoring.yaml` (a repeated
story counts once per list) and picks the winner. Calls go out as a Message
Batch (50% cheaper, can take minutes; `--sync` makes concurrent calls
instead); rerun the same command to resume an interrupted batch, and pairs
that failed or came back malformed are retried. The report gives the win
counts and rate, the mean score per config, and how many items of each
category each config retrieved.

Only labels are stored (`labels.jsonl`), so `evals.llm_judge.report` can
rescore a run with a different scoring file for free. `--recheck N` re-labels
N random pairs in a fresh order and reports how often the categories and
groupings match the stored labels. The two hand checks separate the causes
of a wrong outcome. `agreement` is blind and item by item: you see one item
the way the judge did (no date, no side, no label) and press `1`-`5` for its
category; it reports how often you match the judge and a table of which
categories you disagree on. Only items in just one list are drawn, since
shared items can't change a winner. `approval` is per player: you see the
pair, each item's label, group, age, and value before and after decay, and
each list's `raw_score` and `recency_adjusted` total and the decision, then answer
`y` or `n` for whether the decision is right. If agreement is high but
approval is low, tune `scoring.yaml`; if agreement is low, fix the rubric.

## Running the news collector

News is stored in `data/news/news.db` (SQLite). If you have history from
before the database (`data/news/items.jsonl`), import it once with
`python -m ffassistant.ingest.migrate`; it skips items already stored and
re-tags everything, and leaves the JSONL files for you to delete.

News only appears in answers if the collector has been running: the answer
stage reads whatever is already in `data/news/` and never fetches feeds itself.
With no stored items, each player's context just says no news was found. Only
tagged items are retrieved; each poll tags what it adds, and to tag items
collected before tagging existed (or after changing the tagger), run once:

```
python -m ffassistant.ingest.index --rebuild
```

Without `--rebuild`, `index` only tags items that have no tags yet.

```
python -m ffassistant.ingest
```

Each run polls every feed once, adds new items to the SQLite database
`data/news/news.db` (gitignored), prints a `[<UTC timestamp>]` line and one status line per feed, tags the new items (printing
`index: tagged N items, embedded M`, or `index: error: ...` if the roster or embedding model couldn't load), and exits (non-zero only if every
feed failed). It does not loop; schedule it. RotoWire's feed holds only the last
few updates, so poll often (every 15 minutes or so is safer than hourly).

Every 15 minutes with cron (`crontab -e`):

```
*/15 * * * * cd /path/to/FFassistant && /path/to/FFassistant/.venv/bin/python -m ffassistant.ingest >> /path/to/FFassistant/data/ingest.log 2>&1
```

Every 15 minutes with launchd (which also catches up on a run missed while the
Mac slept), saved as `~/Library/LaunchAgents/com.ffassistant.ingest.plist`
and loaded with `launchctl load ~/Library/LaunchAgents/com.ffassistant.ingest.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.ffassistant.ingest</string>
  <key>ProgramArguments</key>
  <array>
    <string>/path/to/FFassistant/.venv/bin/python</string>
    <string>-m</string>
    <string>ffassistant.ingest</string>
  </array>
  <key>WorkingDirectory</key>
  <string>/path/to/FFassistant</string>
  <key>StartInterval</key>
  <integer>900</integer>
  <key>RunAtLoad</key>
  <true/>
  <key>StandardOutPath</key>
  <string>/path/to/FFassistant/data/ingest.log</string>
  <key>StandardErrorPath</key>
  <string>/path/to/FFassistant/data/ingest.log</string>
</dict>
</plist>
```

The cron line and the plist both write `data/ingest.log`; create `data/` first if
the collector hasn't run yet.

See [CLAUDE.md](CLAUDE.md) for the working agreement and decision log, and
[API_CONTEXT.md](API_CONTEXT.md) for the nflreadpy data-source reference.
