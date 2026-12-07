import runpy
import sys
from types import SimpleNamespace

import yaml

import ffassistant.answering.generate as generate_module
import ffassistant.clients.nflreadpy_client as nflreadpy_client
import ffassistant.resolution.extract as extract_module
import ffassistant.resolution.validate as validate_module
from ffassistant.answering.models import Answer, Citation
from ffassistant.config import CONFIG_PATH


def _run_main(monkeypatch, argv: list[str], citations: list[Citation] | None = None) -> dict:
    seen = {}

    def fake_extract(prompt, current_week, cfg, debug=False):
        seen.update(prompt=prompt, extract_week=current_week, extract_cfg=cfg, extract_debug=debug)
        return "extracted"

    def fake_validate(extracted, raw_prompt, current_week, cfg):
        seen.update(raw_prompt=raw_prompt, validate_week=current_week, validate_cfg=cfg)
        return SimpleNamespace(rejected=[])

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setattr(nflreadpy_client, "get_current_week", lambda: 9)
    monkeypatch.setattr(extract_module, "extract", fake_extract)
    monkeypatch.setattr(validate_module, "validate", fake_validate)
    def fake_answer(validated, cfg, debug):
        seen.update(answer_cfg=cfg, answer_debug=debug)
        return Answer(answer="ok", citations=citations or [])

    monkeypatch.setattr(generate_module, "answer", fake_answer)
    module_globals = runpy.run_module("ffassistant.__main__", run_name="__main__")
    seen["REQUEST"] = module_globals["REQUEST"]
    return seen


def test_request_comes_from_first_argument(monkeypatch):
    seen = _run_main(monkeypatch, ["ffassistant", "Bijan or Gibbs?"])

    assert seen["prompt"] == "Bijan or Gibbs?"
    assert seen["raw_prompt"] == "Bijan or Gibbs?"


def test_falls_back_to_hardcoded_request(monkeypatch):
    seen = _run_main(monkeypatch, ["ffassistant"])

    assert seen["prompt"] == seen["REQUEST"]
    assert seen["raw_prompt"] == seen["REQUEST"]


def test_extract_and_validate_share_the_current_week(monkeypatch):
    seen = _run_main(monkeypatch, ["ffassistant", "Bijan?"])

    assert seen["extract_week"] == seen["validate_week"] == 9


def test_config_flag_picks_the_config_file(monkeypatch, tmp_path):
    variant = tmp_path / "variant.yaml"
    data = yaml.safe_load(CONFIG_PATH.read_text())
    data["news"]["top_k"] += 1
    variant.write_text(yaml.safe_dump(data))

    seen = _run_main(monkeypatch, ["ffassistant", "--config", str(variant), "Bijan?"])

    assert seen["prompt"] == "Bijan?"
    assert seen["answer_cfg"].news.top_k == data["news"]["top_k"]


def test_debug_is_off_by_default_and_on_with_the_flag(monkeypatch, capsys):
    quiet = _run_main(monkeypatch, ["ffassistant", "Bijan?"])
    loud = _run_main(monkeypatch, ["ffassistant", "--debug", "Bijan?"])

    assert (quiet["extract_debug"], quiet["answer_debug"]) == (False, False)
    assert (loud["extract_debug"], loud["answer_debug"]) == (True, True)
    assert "--- Rejected mentions ---" in capsys.readouterr().out


def test_config_is_loaded_once_and_passed_to_every_stage(monkeypatch):
    seen = _run_main(monkeypatch, ["ffassistant", "Bijan?"])

    assert seen["extract_cfg"] is seen["validate_cfg"] is seen["answer_cfg"]


def test_prints_sources_for_citations(monkeypatch, capsys):
    citation = Citation(
        doc_id="abc",
        title="CeeDee Lamb: Practices fully",
        published_at="2026-10-19T15:00:00+00:00",
        url="https://example.com/abc",
    )

    _run_main(monkeypatch, ["ffassistant", "Lamb?"], citations=[citation])

    out = capsys.readouterr().out
    assert out.endswith(
        "ok\n\nSources:\n- CeeDee Lamb: Practices fully (2026-10-19): https://example.com/abc\n"
    )


def test_no_sources_block_without_citations(monkeypatch, capsys):
    _run_main(monkeypatch, ["ffassistant", "Lamb?"])

    out = capsys.readouterr().out
    assert out.endswith("ok\n")
    assert "Sources:" not in out
