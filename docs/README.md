# Configuration reference

One page per config file: a short note and an example with every field commented. For usage see
the [README](../README.md); for how the code is organized, [CLAUDE.md](../CLAUDE.md).

- [`config.yaml`](config.md): the assistant, the news collector, and retrieval; also the override files evals merge over it
- [`evals/data/specs/<name>.yaml`](spec.md): one eval's week, draw, and configs to compare
- [`evals/data/scoring.yaml`](scoring.md): how the judge's labels become a score
- `.env` (gitignored, repo root): `ANTHROPIC_API_KEY=...`, or use an `ant auth login` profile
