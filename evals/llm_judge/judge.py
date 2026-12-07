"""LLM labeling of several configs' retrieved news: the judge says what each item is about, code scores it."""

from __future__ import annotations

import argparse
import hashlib
import random
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from evals.generate import draw_samples
from evals.llm_judge.report import report_lines
from evals.llm_judge.scoring import groups, load_scoring
from evals.core.models import CATEGORIES, Category, EvalSample, ItemLabel, RunMeta, SampleLabels
from evals.core.news_window import news_coverage_warnings
from evals.core.pairs import Retrieval, check_seasons, doc_ids, rebuild, render_items, retrieve
from evals.core.provenance import git_state
from evals.core.run_store import RunStore, load_samples, samples_path, spec_run_dir, write_samples
from evals.core.spec import load_spec
from ffassistant.answering.sources.news import NewsEntry
from ffassistant.clients.llm_client import (
    LLMClient,
    QueryError,
    QueryRequest,
    StructuredResponse,
    SystemBlock,
    get_llm_client,
)
from ffassistant.config import CONFIG_PATH, Config, load_config

# Haiku-class judges think by default and thinking counts toward this; one label per item.
MAX_TOKENS = 4096

RUBRIC = """You label news items for a fantasy football start/sit assistant.

You get one player and the week's game, their offense's and the opponent
defense's current starters with this season's usage, then a numbered list of
news items. Give every item exactly one category, for this player and this
week. Judge who matters from the starters block, not from what you remember
about a player: a starter with a big role this season matters even if you've
barely heard of them, and a famous name with a small role doesn't.


1. player_role: directly changes the player's availability, health, or role
   this week: injury status, practice participation, depth chart, snap,
   target, or carry share, suspension, trade. Not passing mentions of the
   player in roundups, previews, or fantasy columns, and not off-field stories
   that don't affect his playing.
2. own_offense: another player or coach on the player's team whose status or
   role affects the player's opportunity or efficiency: quarterback,
   receivers, running backs, tight ends, offensive line, play-caller changes.
3. opponent_defense: the opposing team's defense: defensive players' injuries
   and returns, key defenders, defensive scheme or coordinator changes. News
   about the player's own team's defense is game_context.
4. game_context: affects how this specific game plays out: weather, venue,
   rest or travel, the opponent's offense, and the player's own team's defense
   (both shape game script).
5. unrelated: anything else, including tangential mentions of the player,
   other games, front-office news, and recaps with nothing on availability or
   usage.

When an item fits several categories, pick the first that applies.

same_as: if an item reports the same news as an earlier item (another outlet
or another wording of the same event), give that item's id; otherwise null.
A later update on the same subject ("back practicing", then "cleared to play")
is new news, not same_as.

Label every item, each id exactly once, with a reason of one short sentence."""

RUBRIC_VERSION = hashlib.sha256("\n".join([RUBRIC, *CATEGORIES]).encode()).hexdigest()[:12]


class ItemVerdict(BaseModel):
    id: int
    category: Category
    same_as: int | None = Field(description="An earlier id that reports the same news, or null.")
    reason: str = Field(description="One short sentence.")


class JudgeLabels(BaseModel):
    items: list[ItemVerdict]


def shown_items(retrieval: Retrieval, rng: random.Random) -> list[NewsEntry]:
    """Every config's items, each once, shuffled so position says nothing about which list it's from."""
    union = retrieval.union()
    rng.shuffle(union)
    return union


def check_labels(verdict: JudgeLabels, n: int) -> str | None:
    """Why the judge's labels for n items are unusable, or None if they're valid."""
    ids = [item.id for item in verdict.items]
    if sorted(ids) != list(range(1, n + 1)):
        missing = sorted(set(range(1, n + 1)) - set(ids))
        unknown = sorted(set(ids) - set(range(1, n + 1)))
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        return f"ids missing {missing}, unknown {unknown}, repeated {repeated}"
    for item in verdict.items:
        if item.same_as is not None and (item.same_as == item.id or not 1 <= item.same_as <= n):
            return f"item {item.id} has same_as {item.same_as}"
    return None


def _record(retrieval: Retrieval, shown: list[NewsEntry], items: list[ItemLabel]) -> SampleLabels:
    return SampleLabels(
        gsis_id=retrieval.sample.gsis_id,
        cutoff=retrieval.cutoff.isoformat(timespec="seconds"),
        lists={name: doc_ids(entries) for name, entries in retrieval.lists.items()},
        shown_order=doc_ids(shown),
        items=items,
    )


def to_labels(retrieval: Retrieval, shown: list[NewsEntry], verdict: JudgeLabels) -> SampleLabels:
    """The judge's numbered labels as a record keyed by doc_id."""
    doc_id = {i: entry.doc_id for i, entry in enumerate(shown, 1)}
    items = [
        ItemLabel(
            doc_id=doc_id[item.id],
            published_at=shown[item.id - 1].published_at,
            category=item.category,
            same_as_doc_id=None if item.same_as is None else doc_id[item.same_as],
            reason=item.reason,
        )
        for item in sorted(verdict.items, key=lambda item: item.id)
    ]
    return _record(retrieval, shown, items)


@dataclass
class Recheck:
    """How often a fresh labeling matched the stored one: per item, and per pair of items."""

    pairs: int = 0
    items: int = 0
    same_category: int = 0
    item_pairs: int = 0
    same_grouping: int = 0  # both labelings put the two items in one group, or both kept them apart
    linked_either: int = 0  # item pairs grouped together in at least one labeling
    linked_both: int = 0  # ... in both


def label_agreement(labelings: list[tuple[SampleLabels, SampleLabels]]) -> Recheck:
    """Category and grouping agreement between (stored, fresh) labelings of the same pairs."""
    result = Recheck(pairs=len(labelings))
    for stored, fresh in labelings:
        old = {item.doc_id: item.category for item in stored.items}
        new = {item.doc_id: item.category for item in fresh.items}
        shared = [doc_id for doc_id in stored.shown_order if doc_id in new]
        result.items += len(shared)
        result.same_category += sum(old[doc_id] == new[doc_id] for doc_id in shared)
        old_group, new_group = groups(stored.items), groups(fresh.items)
        for x, y in combinations(shared, 2):
            result.item_pairs += 1
            was, now = old_group[x] == old_group[y], new_group[x] == new_group[y]
            result.same_grouping += was == now
            result.linked_either += was or now
            result.linked_both += was and now
    return result


def recheck_lines(recheck: Recheck) -> list[str]:
    lines = [f"Recheck ({recheck.pairs} pairs re-labeled):"]
    if recheck.items:
        lines.append(
            f"  category agreement: {recheck.same_category / recheck.items:.0%} of {recheck.items} items"
        )
    if recheck.item_pairs:
        lines.append(
            f"  grouping agreement: {recheck.same_grouping / recheck.item_pairs:.0%} "
            f"of {recheck.item_pairs} item pairs"
        )
        if recheck.linked_either:
            lines.append(
                f"  link agreement (the informative one): {recheck.linked_both / recheck.linked_either:.0%} "
                f"of {recheck.linked_either} item pairs grouped together in either labeling"
            )
        else:
            lines.append("  link agreement: no items were grouped together in either labeling")
    return lines


@dataclass
class LLMJudge:
    """The configs to compare by name, the run's meta (with the judge model), and the client that runs it.
    rng draws and shuffles the samples a recheck re-labels."""

    cfgs: dict[str, Config]
    meta: RunMeta
    client: LLMClient
    rng: random.Random = field(default_factory=random.Random)

    def run(
        self, samples: list[EvalSample], run_dir: Path, sync: bool = False, workers: int = 8
    ) -> list[SampleLabels]:
        """Labels every sample not already in the run and appends one record per sample.
        A sample whose call fails or returns invalid labels isn't written, so the next run retries it."""
        check_seasons(samples, *self.cfgs.values())
        store = RunStore.create(run_dir, self.meta)
        done = {labels.gsis_id for labels in store.labels()}

        records: list[SampleLabels] = []
        to_label: list[tuple[Retrieval, list[NewsEntry]]] = []
        for sample in samples:
            if sample.gsis_id in done:
                continue
            retrieval = retrieve(sample, self.cfgs)
            if retrieval is None:
                continue
            if retrieval.identical:
                records.append(_record(retrieval, [], []))
            else:
                # Seeded per sample, so a rerun sends the same requests and can resume a batch.
                to_label.append((retrieval, shown_items(retrieval, random.Random(sample.gsis_id))))

        labeled = self._label(to_label, sync, workers, store.batch_file)
        records += [record for record in labeled if record is not None]
        store.append_labels(records)
        return store.labels()

    def _label(
        self,
        to_label: list[tuple[Retrieval, list[NewsEntry]]],
        sync: bool,
        workers: int,
        job_file: Path | None,
    ) -> list[SampleLabels | None]:
        """One record per sample, in order; None where the call failed or the labels were invalid."""
        requests = [
            QueryRequest(
                model=self.meta.judge_model,
                system=[SystemBlock(RUBRIC, cache=True)],
                user_content=render_items(retrieval, shown),
                output_model=JudgeLabels,
                max_tokens=MAX_TOKENS,
            )
            for retrieval, shown in to_label
        ]
        if sync:
            responses = self.client.query_many(requests, workers, progress=True)
        else:
            responses = self.client.query_batch(requests, job_file=job_file)

        records = []
        for (retrieval, shown), response in zip(to_label, responses):
            problem = _problem(response, len(shown))
            if problem:
                print(f"labels failed for {retrieval.sample.full_name}: {problem}")
                records.append(None)
            else:
                records.append(to_labels(retrieval, shown, response.parsed))
        return records

    def recheck(
        self, samples: list[EvalSample], run_dir: Path, n: int, sync: bool = False, workers: int = 8
    ) -> Recheck:
        """Re-labels n random labeled samples with a fresh shuffle and compares with the stored labels,
        which are left as they are. A batch here isn't resumable; an interrupted recheck starts over."""
        store = RunStore.open(run_dir)
        by_id = {sample.gsis_id: sample for sample in samples}
        pool = [labels for labels in store.labels() if not labels.identical]
        stored, to_label = [], []
        any_cfg = next(iter(self.cfgs.values()))
        for labels in self.rng.sample(pool, min(n, len(pool))):
            retrieval = rebuild(by_id[labels.gsis_id], labels.lists, any_cfg)
            if retrieval is not None:
                stored.append(labels)
                to_label.append((retrieval, shown_items(retrieval, self.rng)))
        fresh = self._label(to_label, sync, workers, job_file=None)
        return label_agreement([(old, new) for old, new in zip(stored, fresh) if new is not None])


def _problem(response: StructuredResponse | QueryError, n: int) -> str | None:
    if isinstance(response, QueryError):
        return response.message
    return check_labels(response.parsed, n)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m evals.llm_judge")
    parser.add_argument("spec", type=Path, help="eval spec, e.g. evals/data/specs/rankers.yaml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="base config the spec's configs override")
    parser.add_argument("--sync", action="store_true", help="concurrent calls instead of a batch")
    parser.add_argument("--workers", type=int, default=8, help="concurrent calls with --sync")
    parser.add_argument("--full", action="store_true", help="report every pair of configs, not just each against the first")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    base = load_config(args.config)
    overrides = spec.overrides()
    cfgs = {name: load_config(args.config, [override]) for name, override in overrides.items()}
    run_dir = spec_run_dir(args.spec)
    # Drawn once and kept, so the run judges the same frozen players however often it's resumed.
    samples_file = samples_path(run_dir)
    if not samples_file.exists():
        for warning in news_coverage_warnings(base, spec.week):
            print(warning)
        write_samples(samples_file, draw_samples(base, spec.week, spec.n, spec.seed, spec.min_ppg))
    samples = load_samples(samples_file)

    commit, dirty = git_state()
    meta = RunMeta(
        samples=str(samples_file),
        configs=overrides,
        judge_model=base.llm.judge_model,
        rubric_version=RUBRIC_VERSION,
        commit=commit,
        dirty=dirty,
    )
    judge = LLMJudge(cfgs, meta, get_llm_client(base.llm))
    labels = judge.run(samples, run_dir, sync=args.sync, workers=args.workers)
    print()
    # The stored meta, so a resumed run reports the commit it was created at.
    print("\n".join(report_lines(labels, RunStore.open(run_dir).meta, load_scoring(), args.full)))
    if spec.recheck:
        recheck = judge.recheck(samples, run_dir, spec.recheck, sync=args.sync, workers=args.workers)
        print("\n".join(recheck_lines(recheck)))


if __name__ == "__main__":
    main()
