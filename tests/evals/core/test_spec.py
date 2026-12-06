import pytest
from pydantic import ValidationError

from evals.core.spec import load_spec
from ffassistant.config import load_config


def _spec(tmp_path, text: str):
    path = tmp_path / "spec.yaml"
    path.write_text(text)
    return load_spec(path)


def test_configs_can_be_files_or_inline_overrides_in_spec_order(tmp_path):
    spec = _spec(
        tmp_path,
        "week: 13\nconfigs:\n  bm25: evals/data/configs/bm25.yaml\n  dense: {news: {ranker: dense}}\n",
    )

    assert (spec.week, spec.n, spec.seed, spec.recheck) == (13, 30, 0, 5)
    assert spec.overrides() == {"bm25": {"news": {"ranker": "bm25"}}, "dense": {"news": {"ranker": "dense"}}}
    assert list(spec.overrides()) == ["bm25", "dense"]  # the first is the baseline


def test_inline_overrides_merge_like_files():
    cfg = load_config(overrides=[{"news": {"ranker": {"bm25": 1, "dense": 1}}}])

    assert cfg.news.ranker == {"bm25": 1, "dense": 1}


@pytest.mark.parametrize(
    "text, problem",
    [
        ("week: 13\nconfigs:\n  bm25: evals/data/configs/bm25.yaml\n", "at least two configs"),
        ("week: 13\nweeks: 2\nconfigs: {a: {}, b: {}}\n", "weeks"),
        ("configs: {a: {}, b: {}}\n", "week"),
    ],
)
def test_bad_specs_raise(tmp_path, text, problem):
    with pytest.raises(ValidationError, match=problem):
        _spec(tmp_path, text)


def test_the_example_specs_load_and_their_configs_validate():
    from ffassistant.config import REPO_ROOT

    for path in (REPO_ROOT / "evals" / "data" / "specs").glob("*.yaml"):
        spec = load_spec(path)
        for overrides in spec.overrides().values():
            load_config(overrides=[overrides])
