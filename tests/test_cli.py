"""CLI tests: the real Gemini client is replaced by the fake LLM."""

from __future__ import annotations

import pytest

from evaluai import cli
from evaluai.db import Database
from evaluai.llm import LLMError, LLMQuotaError
from evaluai.orchestrator import Orchestrator
from evaluai.schemas import VerifiedQuestion
from tests.conftest import GEN_MODEL, VER_MODEL, FakeLLM, make_answer, make_question
from tests.test_planner_tutor import feedback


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


def test_prepare_demo_is_resumable(env, monkeypatch, capsys, tmp_path):
    db = Database(tmp_path / "test.db")
    qid = db.save_question(VerifiedQuestion(question=make_question()))  # correct option: B
    output = str(tmp_path / "demo.json")
    command = ["prepare-demo", "--workers", "1", "--output", output]

    def use(responses):
        llm = FakeLLM(responses)
        monkeypatch.setattr(cli, "GeminiClient", lambda *a, **k: llm)
        return llm

    use([feedback(), LLMError("503"), LLMQuotaError("429")])
    assert cli.main(command) == 0
    assert set(db.all_feedback(qid)) == {"A"}
    assert "1 of 3 explanations generated; run again" in capsys.readouterr().out

    llm = use([feedback(), feedback()])
    assert cli.main(command) == 0
    assert len(llm.requests) == 2  # only the missing ones
    assert set(db.all_feedback(qid)) == {"A", "C", "D"}

    use([feedback(diagnosis="Sumaste en vez de restar."), LLMError("503")])
    assert cli.main([*command, "--redo", f"{qid}A", f"{qid}C"]) == 0
    saved = db.all_feedback(qid)
    assert saved["A"].diagnosis == "Sumaste en vez de restar."  # rewritten
    assert saved["C"].diagnosis == feedback().diagnosis  # API failed: the old one stays
    db.close()


def test_redteam_compare_never_overwrites_the_main_report(env, monkeypatch, tmp_path):
    from evaluai import redteam

    db = Database(tmp_path / "test.db")
    db.save_question(VerifiedQuestion(question=make_question()))
    main = tmp_path / "redteam.json"
    main.write_text("main report", encoding="utf-8")
    monkeypatch.setattr(redteam, "REDTEAM_PATH", main)
    monkeypatch.setattr(redteam, "COMPARE_DIR", tmp_path / "cmp")
    monkeypatch.setattr(cli, "GeminiClient", lambda *a, **k: FakeLLM([make_answer()]))

    assert cli.main(["redteam", "--compare"]) == 0
    assert main.read_text(encoding="utf-8") == "main report"
    assert redteam.load_report(tmp_path / "cmp" / f"{VER_MODEL}.json").total == 1


def test_redteam_refuses_to_replace_another_models_report(env, tmp_path, capsys):
    from evaluai import redteam

    path = tmp_path / "redteam.json"
    saved = redteam.RedTeamReport(verifier_model="other", run_date="2026-12-15").to_json()
    path.write_text(saved, encoding="utf-8")
    assert cli.main(["redteam", "--output", str(path)]) == 1
    assert "--compare" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == saved
