from evals.llm_judge.report import report_lines
from evals.models import RunMeta
from tests.evals.helpers import SAMPLES
from tests.evals.llm_judge.helpers import A_WINS, SCORING, labeled

META = RunMeta(samples="s.jsonl", a_config="a.yaml", b_config="b.yaml", judge_model="m", rubric_version="v")


def test_counts_rate_mean_score_and_categories():
    labels = [labeled(SAMPLES[0], A_WINS), labeled(SAMPLES[1], {}, a=["x"], b=["x"])]

    lines = report_lines(labels, META, SCORING)

    assert lines[0] == "Results (2 pairs, judge m, rubric v):"
    assert lines[1:5] == [
        "  A (a.yaml): 1 wins", "  B (b.yaml): 0 wins", "  ties: 0", "  identical (not sent to the judge): 1",
    ]
    assert "  mean score over 1 labeled pairs: A 4.00, B -0.50" in lines
    assert "    player_role                      1     0" in lines
    assert "    unrelated                        0     1" in lines


def test_a_different_scoring_file_changes_winners_without_llm_calls():
    labels = [labeled(SAMPLES[0], {"a-item": "game_context", "b-item": "unrelated"})]
    weights = SCORING.weights.model_copy(update={"unrelated": 2})

    default = report_lines(labels, META, SCORING)
    rescored = report_lines(labels, META, SCORING.model_copy(update={"weights": weights}))

    assert "  A (a.yaml): 1 wins" in default
    assert "  B (b.yaml): 1 wins" in rescored
