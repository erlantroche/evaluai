"""CLI tests: the real Gemini client is replaced by the fake LLM."""

from __future__ import annotations

import pytest

from evaluai import cli
from evaluai.orchestrator import Orchestrator
from tests.conftest import GEN_MODEL, VER_MODEL, FakeLLM, make_answer, make_question


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr("evaluai.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_MODEL_GENERATOR", GEN_MODEL)
    monkeypatch.setenv("GEMINI_MODEL_VERIFIER", VER_MODEL)
    monkeypatch.setenv("EVALUAI_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.delenv("DEMO_MODE", raising=False)


def use_fake_llm(monkeypatch, responses):
    def from_settings(settings, db=None, **_):
        return Orchestrator(
            db, FakeLLM(responses), generator_model=GEN_MODEL, verifier_model=VER_MODEL
        )

    monkeypatch.setattr(cli.Orchestrator, "from_settings", staticmethod(from_settings))


def test_generate_prints_discard_rate(env, monkeypatch, capsys):
    responses = [make_question(), make_answer(chosen_option="C"), make_question(), make_answer()]
    use_fake_llm(monkeypatch, responses + [make_question(), make_answer()])

    assert cli.main(["generate", "-n", "2", "--topic", "algebra", "--difficulty", "1"]) == 0

    out = capsys.readouterr().out
    assert out.count("OK ") == 2
    assert "discard rate: 33%" in out
    assert "verified questions in DB: 2" in out


def test_missing_config_returns_friendly_error(env, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert cli.main(["generate", "-n", "1"]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_stats_works_without_api_key(env, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert cli.main(["stats"]) == 0
    assert "discard rate: 0%" in capsys.readouterr().out
