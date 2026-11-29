from evals.llm_judge.approval import ApprovalCheck, summary_lines, verdict_text
from evals.models import ApprovalJudgment, OrderVerdict
from tests.evals.helpers import SAMPLES
from tests.evals.llm_judge.helpers import judgment, llm_run
from tests.helpers import with_news_dir


def _check(tmp_path, keys):
    presses = iter(keys)
    return ApprovalCheck(with_news_dir(tmp_path / "news"), read_key=lambda: next(presses))


def test_shows_the_pair_a_first_with_the_judges_pick_and_reason(monkeypatch, tmp_path, capsys):
    run = llm_run(monkeypatch, tmp_path, [judgment(SAMPLES[0], "b", reason="SECOND has the injury news.")])

    [record] = _check(tmp_path, ["y"]).run(run, n=1)

    out = capsys.readouterr().out
    assert out.index("Title a-item") < out.index("--- SECOND ---") < out.index("Title b-item")
    assert "Judge: picked SECOND\n  SECOND has the injury news." in out
    assert "y acceptable   n not acceptable" in out
    assert record == ApprovalJudgment(gsis_id="00-1", approved=True)
    assert (run / "approval.jsonl").exists()


def test_n_records_not_acceptable_and_other_keys_are_ignored(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [judgment(SAMPLES[0], "a")])

    [record] = _check(tmp_path, ["left", "x", "n"]).run(run, n=1)

    assert record.approved is False


def test_inconsistent_pair_shows_both_orders_reasons_in_displayed_terms():
    j = judgment(SAMPLES[0], "tie", reason="inconsistent").model_copy(
        update={
            "a_first": OrderVerdict(winner="a", reason="FIRST is fresher."),
            "b_first": OrderVerdict(winner="b", reason="FIRST is fresher."),
        }
    )

    text = verdict_text(j)

    assert "inconsistent across the two orders" in text
    assert "Judge, seeing the lists in this order: picked FIRST\n  FIRST is fresher." in text
    # B was first in that order, so its pick reads as SECOND in the displayed (A first) order.
    assert "reversed): picked SECOND\n  FIRST is fresher." in text


def test_tie_verdict_reads_as_tie():
    assert verdict_text(judgment(SAMPLES[0], "tie", reason="Equal.")) == "Judge: picked tie\n  Equal."


def test_quit_stops_and_rerun_continues(monkeypatch, tmp_path):
    run = llm_run(monkeypatch, tmp_path, [judgment(SAMPLES[0], "a"), judgment(SAMPLES[1], "b")])

    assert _check(tmp_path, ["y", "q"]).run(run, n=2) != []
    records = _check(tmp_path, ["n"]).run(run, n=2)

    assert sorted(r.gsis_id for r in records) == sorted(s.gsis_id for s in SAMPLES)


def test_summary_rate():
    records = [ApprovalJudgment(gsis_id=str(i), approved=i < 3) for i in range(4)]

    assert summary_lines(records)[0].startswith("Approved: 75% of 4 verdicts")
