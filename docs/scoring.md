# Scoring: `evals/data/scoring.yaml`

How the judge's labels become a score for each config's list. Every field is required and
unknown keys raise. Only the report and the approval check read it, so changing it rescores a
stored run without new LLM calls:

```bash
make report SPEC=rankers SCORING=my.yaml
python -m evals.llm_judge.report evals/data/runs/rankers --scoring my.yaml
```

Repeat `--scoring` (or give `make` several files, `SCORING="a.yaml b.yaml"`) to add a
sensitivity table: the report comes from the first file, then each config's win rate and mean
score under every file. `make approval` takes one.

| Field | Type | Current | Meaning |
| --- | --- | --- | --- |
| `weights` | map | see below | The value of a news item by the category the judge gave it. |
| `half_life_days` | float | `5` | A positive weight halves for every this many days between the item's publication and the sample's cutoff. Must be above 0 (not checked at load). Negative weights don't decay. |
| `tie_margin` | float | `0.25` | Two configs whose scores differ by this much or less are a tie for that player. |
| `redundancy_penalty` | float | `-0.25` | Added once for each item repeating news already in the same list (a repeated `same_as` group). Not decayed. Use a negative number to penalize. |

## `weights`

All five categories are required. The judge gives each item the first category that applies, in
this order:

| Category | Current | The item... |
| --- | --- | --- |
| `player_role` | `4` | changes the player's availability, health, or role this week |
| `own_offense` | `3` | is about a teammate or coach whose status or role affects the player's opportunity |
| `opponent_defense` | `2` | is about the opposing defense: injuries, key defenders, scheme |
| `game_context` | `1` | affects how the game plays out: weather, venue, the opponent's offense, the player's own defense |
| `unrelated` | `-0.5` | is anything else |

## How a list is scored

For each config's list of items for a player:

1. Each item's value is its category weight, decayed by age if the weight is positive:
   `weight x 0.5 ^ (age_days / half_life_days)`.
2. Items the judge marked as the same news (`same_as`, resolved transitively) form a group, and
   only the group's best item counts.
3. The list's score is the sum over groups, plus `redundancy_penalty` per repeated item.

Full lists are scored, so items every config retrieved cancel out of the comparison.
