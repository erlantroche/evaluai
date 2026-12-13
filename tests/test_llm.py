"""GeminiClient error handling with a stubbed SDK client (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors

from evaluai.llm import GeminiClient, LLMError, LLMOutputError, LLMQuotaError
from evaluai.schemas import VerifierAnswer

VALID_JSON = (
    '{"reasoning": "ok", "chosen_option": "B", "well_posed": true, "answer_expression": "4"}'
)


def api_error(code: int) -> errors.APIError:
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "status": "TEST", "message": "test"}})


def make_client(outcomes: list) -> tuple[GeminiClient, list[float]]:
    """Client whose SDK call returns/raises `outcomes` in order; sleeps are recorded, not done."""
    client = GeminiClient("test-key-not-real", max_attempts=3)
    sleeps: list[float] = []
    client._sleep = sleeps.append
    queue = list(outcomes)

    def generate_content(**_: object):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    client._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return client, sleeps


def call(client: GeminiClient):
    return client.generate(model="m", system="s", prompt="p", schema=VerifierAnswer)


def test_parses_structured_output():
    client, _ = make_client([VALID_JSON])
    assert call(client).chosen_option == "B"
    assert client.stats.calls == 1


@pytest.mark.parametrize("code", [429, 503])
def test_retries_transient_errors_then_succeeds(code):
    client, sleeps = make_client([api_error(code), VALID_JSON])
    assert call(client).chosen_option == "B"
    assert client.stats.calls == 2 and len(sleeps) == 1


def test_quota_error_after_retries_exhausted():
    client, sleeps = make_client([api_error(429)] * 3)
    with pytest.raises(LLMQuotaError):
        call(client)
    assert client.stats.calls == 3 and len(sleeps) == 2


def test_auth_errors_are_not_retried_and_hint_at_config():
    client, sleeps = make_client([api_error(400)])
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        call(client)
    assert client.stats.calls == 1 and sleeps == []


@pytest.mark.parametrize("text", ["", "not json", '{"chosen_option": "Z"}'])
def test_invalid_output_raises_output_error(text):
    client, _ = make_client([text])
    with pytest.raises(LLMOutputError):
        call(client)


def test_network_errors_are_retried_then_reported():
    client, sleeps = make_client([ConnectionError("down")] * 3)
    with pytest.raises(LLMError, match="network error"):
        call(client)
    assert client.stats.calls == 3 and len(sleeps) == 2
