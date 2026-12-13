"""LLM access layer: a tiny protocol plus the Gemini implementation.

Agents depend only on `LLMClient`, so tests can plug in a fake client and never
spend real quota.
"""

from __future__ import annotations

import importlib
import logging
import time
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

RETRYABLE_CODES = frozenset({429, 500, 502, 503, 504})
REQUEST_TIMEOUT_MS = 90_000


def _network_errors() -> tuple[type[BaseException], ...]:
    """Transport errors of whichever HTTP library the SDK uses (httpx2 or httpx)."""
    found: list[type[BaseException]] = [ConnectionError, TimeoutError]
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except (ImportError, AttributeError):
            continue
    return tuple(found)


NETWORK_ERRORS = _network_errors()


class LLMError(RuntimeError):
    """Any failure talking to the LLM."""


class LLMQuotaError(LLMError):
    """Rate limit or quota still exceeded after retries."""


class LLMOutputError(LLMError):
    """The model answered, but not with valid structured output."""


@dataclass
class UsageStats:
    """Counts every HTTP request sent (retries included) and time spent."""

    calls: int = 0
    seconds: float = 0.0


class LLMClient(Protocol):
    stats: UsageStats

    def generate(self, *, model: str, system: str, prompt: str, schema: type[T]) -> T:
        """Return the model's answer parsed into `schema`."""
        ...


def _is_retryable(exc: BaseException) -> bool:
    from google.genai import errors

    if isinstance(exc, errors.APIError):
        return exc.code in RETRYABLE_CODES
    return isinstance(exc, NETWORK_ERRORS)


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    code = getattr(exc, "code", type(exc).__name__)
    wait = state.next_action.sleep if state.next_action else 0
    model = state.args[0] if state.args else "?"
    logger.warning("%s: error %s; retry %d in %.0fs", model, code, state.attempt_number, wait)


class GeminiClient:
    """Gemini Developer API client with structured output and retries (tenacity)."""

    def __init__(self, api_key: str, *, max_attempts: int = 4, max_wait: float = 40.0) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
        )
        self._max_attempts = max_attempts
        self._max_wait = max_wait
        self._sleep = time.sleep  # replaceable in tests
        self.stats = UsageStats()

    def generate(self, *, model: str, system: str, prompt: str, schema: type[T]) -> T:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
        )
        retrying = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential(multiplier=2, min=2, max=self._max_wait),
            retry=retry_if_exception(_is_retryable),
            before_sleep=_log_retry,
            sleep=self._sleep,
            reraise=True,
        )
        try:
            response = retrying(self._send, model, prompt, config)
        except errors.APIError as exc:
            if exc.code == 429:
                raise LLMQuotaError(f"{model}: rate limit or quota exceeded.") from exc
            if exc.code in (400, 401, 403, 404):
                raise LLMError(
                    f"{model}: request rejected ({exc.code} {exc.status}). "
                    "Check GEMINI_API_KEY and the model names."
                ) from exc
            raise LLMError(f"{model}: API error ({exc.code} {exc.status}).") from exc
        except NETWORK_ERRORS as exc:
            raise LLMError(f"{model}: network error while contacting Gemini.") from exc

        text = response.text
        if not text:
            raise LLMOutputError(f"Empty response for {schema.__name__}.")
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMOutputError(
                f"Invalid {schema.__name__} from model ({exc.error_count()} errors)."
            ) from exc

    def _send(self, model: str, prompt: str, config: object):
        self.stats.calls += 1
        start = time.perf_counter()
        try:
            return self._client.models.generate_content(model=model, contents=prompt, config=config)
        finally:
            self.stats.seconds += time.perf_counter() - start
