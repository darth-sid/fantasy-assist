# Fantasy Football Start/Sit RAG Assistant

Ask a start/sit question in plain English; it pulls stats, schedule, matchup,
injury report, and recent news for each player and has an LLM make the call,
citing the news it used.

## Setup

Python 3.12+ (developed on 3.14).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put Anthropic API credentials in a `.env` at the repo root
(`ANTHROPIC_API_KEY=...`), the environment, or an `ant auth login` profile.

Settings live in `config.yaml` (season, models, feeds, news retrieval). Every
command below takes `--config path/to/other.yaml` to use a different file.
[`docs/`](docs/README.md) lists every field of `config.yaml`, eval specs, and
`scoring.yaml`.

## Asking a question

```bash
python -m ffassistant "Lamb or Jefferson this week?"
python -m ffassistant "Should I start Chase in week 12, half PPR?"
```

Week defaults to the current one and scoring to PPR. Players it can't
resolve are named in the answer; if none resolve, it prints why and exits 1.
Cited news is listed under `Sources:`.

`--debug` also prints how the request was parsed, prompt-cache usage, the news
ranking (which items each bucket picked and their scores), and the full context
sent to the LLM.

News only shows up if the collector below has been running; with no stored
news, the answer says so.

## Collecting news

```bash
python -m ffassistant.ingest
```

Polls each feed once, stores new items in `data/news/news.db`, tags them with
the players and teams they mention, embeds them for the dense ranker, and
exits. It prints one line per feed and `index: tagged N items, embedded M`,
and appends the same as one JSON line to `data/news/ingest.jsonl`, the poll
record; it exits non-zero only if every feed failed. The first run downloads a ~70 MB
embedding model into `.cache/fastembed`.

It doesn't loop, so schedule it. RotoWire's feed only holds the last few
updates, so poll about every 15 minutes.

**cron** (`crontab -e`):

```
*/15 * * * * cd /path/to/FFassistant && /path/to/FFassistant/.venv/bin/python -m ffassistant.ingest > /dev/null 2>> /path/to/FFassistant/data/ingest.err
```

**launchd** (also catches up on runs missed while the Mac slept): save as
`~/Library/LaunchAgents/com.ffassistant.ingest.plist`, then
`launchctl load ~/Library/LaunchAgents/com.ffassistant.ingest.plist`.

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
  <string>/dev/null</string>
  <key>StandardErrorPath</key>
  <string>/path/to/FFassistant/data/ingest.err</string>
</dict>
</plist>
```

The poll record is written by the collector itself, so stdout is discarded;
point it at a file instead (e.g. `data/ingest.log`) to keep the readable
lines too. Errors and warnings go to `data/ingest.err`; create `data/` first
if the collector hasn't run yet.

**Coverage.** Polls missed while the machine slept leave gaps, and RotoWire
only lists its last few updates, so a gap can lose news for good. To see how
well the news an eval week reads was collected:

```bash
python -m evals.coverage [--week 12] [--days 7]
```

It prints a day x hour grid (local time) of the polls that ran in that week's
news window (`news.lookback_days` days before each game's cutoff, as the
answer reads; `--days` overrides it, and week defaults to the current one).
Each 15-minute slot is one mark, in time order (four per hour): green where a
poll ran, red where none did, amber where one ran but a feed listed only new
items (older ones were likely missed). Then the share of slots that ran and
the longest gap. Piped or with `NO_COLOR`, the marks are `█`, `·`, and `!`.

Drawing a sample (`evals.generate`, or a spec's first run) also warns, without
stopping, when the week's news window starts before the earliest item in the
news store (the start of the window then has no collected news), or when polls
ran in under 80% of the window's slots (the share `evals.coverage` prints).

**Re-indexing.** After changing the tagger or embedding model, or to pick up
roster moves, re-tag and re-embed everything:

```bash
python -m ffassistant.ingest.index --rebuild
```

Without `--rebuild` it only catches up on items not yet tagged or embedded.
Old JSONL history (`data/news/items.jsonl`) can be imported once with
`python -m ffassistant.ingest.migrate`.

## Choosing a news ranker

The player's own news is always newest first. Team and opponent news are
ranked by `news.ranker` in `config.yaml`:

- `bm25` (default): keyword relevance to `news.query_team` / `news.query_opponent`
- `dense`: embedding similarity to `news.query_team_dense` / `news.query_opponent_dense`
- `recency`: newest first

Or give `ranker` a map of ranker -> weight to fuse several with reciprocal
rank fusion (an item's score is the sum of `weight / (rrf_k + its rank)`
across them, with `news.rrf_k` set to 60 in `config.yaml`). `evals/data/configs/hybrid.yaml` fuses
all three:

```yaml
news:
  ranker:  # leave one out to exclude it
    bm25: 1
    dense: 1
    recency: 1
```

An item one ranker skips (no keyword match, no vector) still ranks through the
others. A later override's `ranker` map replaces an earlier one whole, so
stacking `news: {ranker: {bm25: 1, dense: 1}}` after `hybrid.yaml` fuses just
those two.

Both BM25 and dense rank each item with its tagged players' positions
appended ("cornerback safety secondary defense"), since most news never says
a player's position. Positions are recorded when items are tagged, so after
upgrading run `python -m ffassistant.ingest.index --rebuild` once.

Rerun a question with `--debug` to see what each ranker picks.

## Comparing configs

An eval is a stored spec in `evals/data/specs/<name>.yaml`: the week, how many
players to draw, and the configs to compare, each an override file or the
same overrides inline, merged over `config.yaml`. The first config is the
baseline.

```yaml
week: 13
n: 30          # players, weighted toward productive ones (seed: 0, min_ppg: 5.0)
recheck: 5     # labeled samples re-labeled to check the judge's consistency; 0 skips it
configs:
  bm25: evals/data/configs/bm25.yaml                          # baseline
  dense: evals/data/configs/dense.yaml
  hybrid-no-recency: {news: {ranker: {bm25: 1, dense: 1}}}
```

The players' news is frozen at the moment they're drawn, and the run lives in
`evals/data/runs/<name>/` (gitignored); every command can be rerun to resume.
`evals/data/specs/rankers.yaml` compares the rankers.

### LLM-judged (recommended)

```bash
make eval SPEC=rankers                 # draw players once, label, report, recheck
make eval SPEC=rankers FULL=1          # the same, reporting every pair of configs
make report SPEC=rankers               # rescore the same labels, no LLM calls
make report SPEC=rankers FULL=1        # every pair of configs, not just each vs the baseline
make report SPEC=rankers SCORING=my.yaml
make report SPEC=rankers SCORING="evals/data/scoring.yaml my.yaml"   # plus a sensitivity table
make agreement SPEC=rankers            # you label items blind, compared with the judge
make agreement SPEC=rankers PER_CATEGORY=10   # 10 items of each judge category instead
make approval SPEC=rankers             # you review whole decisions
```

Optional: `SYNC=1` for concurrent calls instead of a Message Batch (batches
are half price but can take minutes), `CHECK_N=20` reviews for the hand
checks.

For each player, the judge labels every item any config retrieved, in one call
however many configs there are (`player_role`, `own_offense`,
`opponent_defense`, `game_context`, `unrelated`, and which items repeat the
same story). `evals/data/scoring.yaml` turns labels into each config's score:
category weights, a recency half-life, a penalty for each item repeating a
story already in its own list, and a tie margin. The report compares each
config with the baseline (wins, losses, ties, the win rate with a 95%
interval, sign-test p-value, and the Holm-adjusted p-value across the report's
comparisons), shows each config's score distribution
(mean, median, middle half, range), and how many items of each category each
config retrieved. With several scoring files, the report (from the first) is
followed by a table of each config's win rate against the baseline excluding
ties and its mean score under every file, to show whether the result depends on
the weights. Changing a spec's configs means a new spec name; a run refuses to
resume with different configs.

The recheck compares a fresh labeling with the stored one: category agreement,
grouping agreement over every pair of items (inflated, since most pairs are never
grouped), and link agreement, the informative one: of the item pairs grouped
together in either labeling, the share grouped together in both.

The report's header shows the git commit the run was created at, with a warning
if the working tree had uncommitted changes then (a run made before this was
recorded says "commit unknown").

The hand checks narrow down a wrong outcome:

- `agreement` shows one item at a time the way the judge saw it; press `1`-`5`
  for its category. Low agreement means the judge's rubric needs work.
  `--per-category N` draws N items for each judge category (all of a category
  with fewer), so rare categories get checked too; the summary then shows
  agreement per judge category. `-n` draws at random as before.
- `approval` shows one player's lists in random order (LIST 1, LIST 2, ...)
  with every label, each item's value before and after recency decay, each
  list's `raw_score` / `recency_adjusted` total and `redundant` count, and the
  best list; press `y` / `n`. High agreement with low approval means
  `scoring.yaml` needs tuning.

The same steps without make:

```bash
python -m evals.llm_judge evals/data/specs/rankers.yaml [--sync] [--full]
python -m evals.llm_judge.report evals/data/runs/rankers [--scoring my.yaml [--scoring other.yaml]] [--full]
python -m evals.llm_judge.agreement evals/data/runs/rankers [-n 20 | --per-category 10]
python -m evals.llm_judge.approval evals/data/runs/rankers -n 20 [--scoring my.yaml]
```

### By hand

Two configs, blind:

```bash
python -m evals.generate --week 13 -n 30 --seed 0 -o evals/data/runs/w13.jsonl
python -m evals.compare evals/data/runs/w13.jsonl -a evals/data/configs/bm25.yaml -b evals/data/configs/recency.yaml -o evals/data/runs/w13-hand
```

For each player you see two lists, FIRST and SECOND, in random order (items in
both are shown once on top). Press ← for first, → for second, ↑ or ↓ for a
tie, `q` to stop. The tally gives the win counts and A's win rate with a 95%
interval and sign-test p-value.

## Tests

```bash
pytest
```

No test touches the network or loads the real embedding model.

## More

[CLAUDE.md](CLAUDE.md) has the design, structure, and decisions;
[API_CONTEXT.md](API_CONTEXT.md) is the nflreadpy reference.
