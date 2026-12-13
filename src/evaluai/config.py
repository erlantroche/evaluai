"""Environment configuration: loading and validation.

Values come from environment variables (a local `.env` file, or Streamlit Cloud
Secrets, which Streamlit exposes as environment variables).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

LLM_VARS = ("GEMINI_API_KEY", "GEMINI_MODEL_GENERATOR", "GEMINI_MODEL_VERIFIER")


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(repr=False)  # never printed
    generator_model: str
    verifier_model: str
    demo_mode: bool
    db_path: Path

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key and self.generator_model and self.verifier_model)


def _as_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_settings(*, require_llm: bool | None = None) -> Settings:
    """Load settings from the environment.

    Args:
        require_llm: if True, fail when Gemini variables are missing. Defaults to
            `not DEMO_MODE`, so demo mode works without an API key.
    """
    load_dotenv(find_dotenv(usecwd=True), override=False)
    env = {name: os.getenv(name, "").strip() for name in LLM_VARS}
    demo_mode = _as_bool(os.getenv("DEMO_MODE"))
    if require_llm is None:
        require_llm = not demo_mode

    if require_llm:
        missing = [name for name, value in env.items() if not value]
        if missing:
            raise ConfigError(
                "Missing environment variables: "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in "
                "(or set them in Streamlit Cloud Secrets)."
            )
        if env["GEMINI_MODEL_GENERATOR"] == env["GEMINI_MODEL_VERIFIER"]:
            raise ConfigError(
                "GEMINI_MODEL_GENERATOR and GEMINI_MODEL_VERIFIER must be different models: "
                "the Verifier must solve each question independently."
            )

    return Settings(
        gemini_api_key=env["GEMINI_API_KEY"],
        generator_model=env["GEMINI_MODEL_GENERATOR"],
        verifier_model=env["GEMINI_MODEL_VERIFIER"],
        demo_mode=demo_mode,
        db_path=Path(os.getenv("EVALUAI_DB_PATH", "evaluai.db").strip() or "evaluai.db"),
    )
