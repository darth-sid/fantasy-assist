from dataclasses import replace
from datetime import datetime, timezone

from evals.pairs import Pair, render_pair
from tests.evals.helpers import SAMPLES, entry

CUTOFF = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


def _entry(doc_id: str, day: int):
    return replace(entry(doc_id), published_at=f"2026-11-{day:02d}T15:00:00+00:00")


def _pair() -> Pair:
    a = [_entry("shared-old", 10), _entry("only-a", 15), _entry("shared-new", 18)]
    b = [_entry("shared-new", 18), _entry("only-b", 16), _entry("shared-old", 10)]
    return Pair(SAMPLES[0], "CIN", "PIT", CUTOFF, a, b)


def _blocks(text: str) -> dict[str, list[str]]:
    blocks, current = {}, None
    for line in text.splitlines():
        if line.startswith("--- "):
            current = line.strip("- ")
            blocks[current] = []
        elif current and line.strip():
            blocks[current].append(line.split(": ", 1)[1])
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
    pair = Pair(SAMPLES[0], "CIN", "PIT", CUTOFF, [_entry("x", 1)], [_entry("y", 2)])

    text = render_pair(pair, "a")

    assert "--- IN BOTH LISTS ---\n  - none" in text
