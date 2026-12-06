from dataclasses import replace
from datetime import datetime, timezone

from evals.core.pairs import Retrieval, render_lists, render_pair
from tests.evals.helpers import SAMPLES, entry

CUTOFF = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


def _entry(doc_id: str, day: int):
    return replace(entry(doc_id), published_at=f"2026-11-{day:02d}T15:00:00+00:00")


def _pair() -> Retrieval:
    a = [_entry("shared-old", 10), _entry("only-a", 15), _entry("shared-new", 18)]
    b = [_entry("shared-new", 18), _entry("only-b", 16), _entry("shared-old", 10)]
    return Retrieval(SAMPLES[0], "CIN", "PIT", CUTOFF, {"a": a, "b": b})


def _blocks(text: str) -> dict[str, list[str]]:
    blocks, current = {}, None
    for line in text.splitlines():
        if line.startswith("--- "):
            current = line.strip("- ")
            blocks[current] = []
        elif current and line.strip():
            blocks[current].append(line.split(": ", 1)[1] if ": " in line else line.strip("- "))
    return blocks


def test_shared_items_shown_once_and_sides_show_only_their_own():
    blocks = _blocks(render_pair(_pair(), "a"))

    assert blocks["IN BOTH LISTS"] == ["Title shared-new", "Title shared-old"]
    assert blocks["FIRST"] == ["Title only-a"]
    assert blocks["SECOND"] == ["Title only-b"]


def test_shared_block_is_the_same_whichever_config_goes_first():
    a_first, b_first = render_pair(_pair(), "a"), render_pair(_pair(), "b")

    assert _blocks(a_first)["IN BOTH LISTS"] == _blocks(b_first)["IN BOTH LISTS"]
    assert _blocks(b_first)["FIRST"] == ["Title only-b"]


def test_no_overlap_shows_none_in_the_shared_block():
    pair = Retrieval(SAMPLES[0], "CIN", "PIT", CUTOFF, {"a": [_entry("x", 1)], "b": [_entry("y", 2)]})

    text = render_pair(pair, "a")

    assert "--- IN BOTH LISTS ---\n  - none" in text


def test_several_lists_show_what_every_list_has_once_then_each_lists_own():
    a = [_entry("all", 18), _entry("ab", 15)]
    b = [_entry("ab", 15), _entry("all", 18), _entry("only-b", 12)]
    c = [_entry("all", 18)]
    retrieval = Retrieval(SAMPLES[0], "CIN", "PIT", CUTOFF, {"a": a, "b": b, "c": c})

    blocks = _blocks(render_lists(retrieval, ["c", "a", "b"], ["LIST 1", "LIST 2", "LIST 3"]))

    assert blocks["IN EVERY LIST"] == ["Title all"]
    assert (blocks["LIST 1"], blocks["LIST 2"], blocks["LIST 3"]) == (["none"], ["Title ab"], ["Title ab", "Title only-b"])
    assert not retrieval.identical
    assert [e.doc_id for e in retrieval.union()] == ["all", "ab", "only-b"]
