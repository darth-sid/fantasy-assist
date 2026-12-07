# Scoring: `evals/data/scoring.yaml`

How the judge's labels become a score per config. Every field is required and unknown keys
raise. Only the report and approval check read it, so a different file rescores a stored run
without LLM calls: `make report SPEC=<name> SCORING=my.yaml`. Pass several files
(`SCORING="a.yaml b.yaml"`, or repeat `--scoring`) for a sensitivity table.

```yaml
weights:                 # an item's value by the first category the judge says applies
  player_role: 4         # changes the player's availability, health, or role this week
  own_offense: 3         # a teammate or coach whose status or role affects the player
  opponent_defense: 2    # the opposing defense: injuries, key defenders, scheme
  game_context: 1        # weather, venue, the opponent's offense, the player's own defense
  unrelated: -0.5        # anything else; negative weights don't decay
half_life_days: 5        # a positive weight halves per this many days before the cutoff; must be > 0
tie_margin: 0.25         # configs scoring within this of each other tie for that player
redundancy_penalty: -0.25  # added per item repeating news already in its own list (same_as); not decayed
```

A list's score is the sum, over groups of items the judge marked as the same news, of the best
item's decayed weight, plus the redundancy penalties. Items every config retrieved cancel out.
