from evals.llm_judge.report import report_lines
from evals.models import RunMeta
from tests.evals.helpers import SAMPLES
from tests.evals.llm_judge.helpers import A_WINS, SCORING, labeled

META = RunMeta(samples="s.jsonl", configs={"a": {}, "b": {}}, judge_model="m", rubric_version="v")


def test_each_config_against_the_baseline_mean_score_and_categories():
    labels = [labeled(SAMPLES[0], A_WINS), labeled(SAMPLES[1], {}, a=["x"], b=["x"])]

    lines = report_lines(labels, META, SCORING)

    assert lines[0] == "Results (2 samples, judge m, rubric v, baseline a):"
    assert lines[1] == "  identical across every config (not sent to the judge): 1"
    assert lines[2] == "  b vs a: 0 wins, 1 losses, 0 ties, 1 identical"
    assert "  mean score over 1 labeled samples: a 4.00, b -0.50" in lines
    assert any(line.split() == ["player_role", "1", "0"] for line in lines)


def test_a_different_scoring_file_changes_winners_without_llm_calls():
    labels = [labeled(SAMPLES[0], {"a-item": "game_context", "b-item": "unrelated"})]
    weights = SCORING.weights.model_copy(update={"unrelated": 2})

    default = report_lines(labels, META, SCORING)
    rescored = report_lines(labels, META, SCORING.model_copy(update={"weights": weights}))

    assert "  b vs a: 0 wins, 1 losses, 0 ties, 0 identical" in default
    assert "  b vs a: 1 wins, 0 losses, 0 ties, 0 identical" in rescored
