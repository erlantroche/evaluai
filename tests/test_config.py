"""Tests for evaluai.config: env loading and validation (fake values, no real .env)."""

from pathlib import Path

import pytest

from evaluai import config
from evaluai.config import LLM_VARS, ConfigError, load_settings

FAKE_KEY = "test-key-not-real"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Hide the developer's shell variables and any real .env file from every test."""
    # find_dotenv() searches upward from config.py, not from the cwd, so chdir alone
    # would not hide a project-level .env: stub load_dotenv as well.
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.chdir(tmp_path)
    for name in (*LLM_VARS, "DEMO_MODE", "EVALUAI_DB_PATH"):
        monkeypatch.delenv(name, raising=False)


def set_llm_env(monkeypatch, generator="gen-model", verifier="ver-model"):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GEMINI_MODEL_GENERATOR", generator)
    monkeypatch.setenv("GEMINI_MODEL_VERIFIER", verifier)


def test_full_env_loads_settings(monkeypatch):
    set_llm_env(monkeypatch)
    settings = load_settings()
    assert settings.gemini_api_key == FAKE_KEY
    assert settings.generator_model == "gen-model"
    assert settings.verifier_model == "ver-model"
    assert settings.demo_mode is False
    assert settings.llm_enabled is True


def test_missing_vars_error_lists_every_name():
    with pytest.raises(ConfigError) as exc_info:
        load_settings()
    for name in LLM_VARS:
        assert name in str(exc_info.value)


def test_missing_vars_error_lists_only_missing_names(monkeypatch):
    set_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_MODEL_VERIFIER", "   ")  # blank counts as missing
    with pytest.raises(ConfigError, match="GEMINI_MODEL_VERIFIER") as exc_info:
        load_settings()
    assert "GEMINI_API_KEY" not in str(exc_info.value)
    assert "GEMINI_MODEL_GENERATOR" not in str(exc_info.value)


def test_identical_models_rejected(monkeypatch):
    set_llm_env(monkeypatch, generator="same-model", verifier="same-model")
    with pytest.raises(ConfigError, match="must be different"):
        load_settings()


@pytest.mark.parametrize("value", ["true", "1", "YES", " on "])
def test_demo_mode_works_without_key(monkeypatch, value):
    monkeypatch.setenv("DEMO_MODE", value)
    settings = load_settings()
    assert settings.demo_mode is True
    assert settings.llm_enabled is False


@pytest.mark.parametrize("value", ["false", "0", ""])
def test_demo_mode_off_still_requires_key(monkeypatch, value):
    monkeypatch.setenv("DEMO_MODE", value)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        load_settings()


def test_require_llm_overrides_demo_mode(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    with pytest.raises(ConfigError):
        load_settings(require_llm=True)


def test_api_key_not_shown_in_repr(monkeypatch):
    set_llm_env(monkeypatch)
    settings = load_settings()
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)
    assert "gen-model" in repr(settings)  # other fields are still visible


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "evaluai.db"), ("   ", "evaluai.db"), ("data/custom.db", "data/custom.db")],
)
def test_db_path(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv("EVALUAI_DB_PATH", value)
    assert load_settings(require_llm=False).db_path == Path(expected)
