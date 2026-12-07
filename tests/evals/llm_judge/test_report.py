from evals.core.models import RunMeta
from evals.llm_judge.report import report_lines, sensitivity_lines
from tests.evals.helpers import SAMPLES
from tests.evals.llm_judge.helpers import A_WINS, SCORING, labeled

META = RunMeta(samples="s.jsonl", configs={"a": {}, "b": {}}, judge_model="m", rubric_version="v")
THREE = META.model_copy(update={"configs": {"a": {}, "b": {}, "c": {}}})


def _three_configs():
    # Sample 1: a has the player news, b junk, c teammate news. Sample 2: every list the same.
    categories = {"a-item": "player_role", "b-item": "unrelated", "c-item": "own_offense"}
    return [
        labeled(SAMPLES[0], categories, c=["c-item"]),
        labeled(SAMPLES[1], {}, a=["x"], b=["x"], c=["x"]),
    ]


def test_each_config_is_compared_with_the_first_by_default():
    lines = report_lines(_three_configs(), THREE, SCORING)

    assert lines[0] == "Results (2 samples, judge m, rubric v, baseline a):"
    assert lines[1] == "  identical across every config (not sent to the judge): 1"
    assert "  b vs a: 0 wins, 1 losses, 0 ties, 1 identical" in lines
    assert "  c vs a: 0 wins, 1 losses, 0 ties, 1 identical" in lines
    assert not any(line.startswith("  c vs b") for line in lines)


def test_full_compares_every_pair():
    lines = report_lines(_three_configs(), THREE, SCORING, full=True)

    assert [line.split(":")[0].strip() for line in lines if " vs " in line] == ["b vs a", "c vs a", "c vs b"]
    assert "  c vs b: 1 wins, 0 losses, 0 ties, 1 identical" in lines


def test_score_distribution_per_config():
    labels = [
        labeled(SAMPLES[0], A_WINS),
        labeled(SAMPLES[1], {"a-item": "game_context", "b-item": "own_offense"}),
    ]

    lines = report_lines(labels, META, SCORING)

    assert "  score over 2 labeled samples (mean, median, middle half, range):" in lines
    a_line = next(line for line in lines if line.strip().startswith("a "))
    assert "mean   2.50" in a_line and "range 1.00 to 4.00" in a_line


def test_category_counts_per_config():
    lines = report_lines(_three_configs(), THREE, SCORING)

    assert any(line.split() == ["player_role", "1", "0", "0"] for line in lines)
    assert any(line.split() == ["own_offense", "0", "0", "1"] for line in lines)


def test_a_different_scoring_file_changes_winners_without_llm_calls():
    labels = [labeled(SAMPLES[0], {"a-item": "game_context", "b-item": "unrelated"})]
    weights = SCORING.weights.model_copy(update={"unrelated": 2})

    default = report_lines(labels, META, SCORING)
    rescored = report_lines(labels, META, SCORING.model_copy(update={"weights": weights}))

    assert "  b vs a: 0 wins, 1 losses, 0 ties, 0 identical" in default
    assert "  b vs a: 1 wins, 0 losses, 0 ties, 0 identical" in rescored


def test_middle_half_stays_within_the_range():
    labels = [
        labeled(SAMPLES[0], A_WINS),
        labeled(SAMPLES[1], {"a-item": "game_context", "b-item": "own_offense"}),
    ]

    a_line = next(line for line in report_lines(labels, META, SCORING) if line.strip().startswith("a "))

    assert "middle 1.75 to 3.25  range 1.00 to 4.00" in a_line


def test_every_comparison_shows_raw_and_holm_adjusted_p_with_a_note():
    lines = report_lines(_three_configs(), THREE, SCORING)

    p_lines = [line for line in lines if "sign test p" in line]
    assert len(p_lines) == 2
    # One loss each: raw p = 1.0 for both.
    assert all("sign test p = 1.000 (Holm-adjusted 1.000)" in line for line in p_lines)
    assert "  p-values are Holm-adjusted across 2 comparisons" in lines
    assert not any("expect about 1 in 20" in line for line in lines)


def test_note_counts_every_pair_with_full():
    lines = report_lines(_three_configs(), THREE, SCORING, full=True)

    assert "  p-values are Holm-adjusted across 3 comparisons" in lines


def test_a_single_comparison_note_is_singular():
    assert "  p-values are Holm-adjusted across 1 comparison" in report_lines([labeled(SAMPLES[0], A_WINS)], META, SCORING)


def test_sensitivity_table_has_a_column_per_scoring_file():
    labels = [labeled(SAMPLES[0], {"a-item": "game_context", "b-item": "unrelated"})]
    flipped = SCORING.model_copy(update={"weights": SCORING.weights.model_copy(update={"unrelated": 2})})

    lines = sensitivity_lines(labels, META, {"scoring.yaml": SCORING, "alt.yaml": flipped})

    assert lines[0] == "Sensitivity to scoring (win rate against a excluding ties, mean score):"
    assert lines[1].split() == ["scoring.yaml", "alt.yaml"]
    assert lines[2].split() == ["b", "0%", "of", "1,", "mean", "-0.50", "100%", "of", "1,", "mean", "2.00"]
    assert len(lines) == 3  # the baseline has no row


def test_report_header_prints_the_commit_and_warns_when_dirty():
    clean = META.model_copy(update={"commit": "a" * 40, "dirty": False})
    dirty = META.model_copy(update={"commit": "b" * 40, "dirty": True})

    assert "  commit " + "a" * 12 in report_lines([], clean, SCORING)
    lines = report_lines([], dirty, SCORING)
    assert "  commit " + "b" * 12 + " + uncommitted changes" in lines
    assert any(line.startswith("  WARNING: the working tree had uncommitted changes") for line in lines)
    assert not any("WARNING" in line for line in report_lines([], clean, SCORING))


def test_a_run_without_provenance_says_commit_unknown():
    assert "  commit unknown" in report_lines([], META, SCORING)
