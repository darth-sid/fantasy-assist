from evals.core.tui import Prompt, ask

PROMPT = Prompt(keys={"y": "yes", "n": "no"}, help="y / n")


def test_ask_prints_the_block_and_returns_the_first_mapped_answer(capsys):
    presses = iter(["x", "left", "n"])

    assert ask("Question 1", "Some body text", PROMPT, lambda: next(presses)) == "no"
    assert capsys.readouterr().out == "\n=== Question 1\nSome body text\n\ny / n\n"
