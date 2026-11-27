"""Exercise Gemini requests and failures without network access."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import errors, types
from httpx2 import ReadTimeout, ConnectError

from config.settings import Settings
from providers.llm_provider import GeminiProvider
from shared.enums import MessageRole
from shared.exceptions import ConfigurationError, ProviderError
from shared.interfaces import LLMProvider
from shared.schemas import Message


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None, llm_provider="gemini", llm_model="test-model",
        gemini_api_key="dummy-secret", request_timeout=1, log_level="INFO",
    )


@pytest.fixture
def client() -> MagicMock:
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=types.GenerateContentResponse(
        candidates=[types.Candidate(
            content=types.Content(parts=[types.Part(text="Xin chào!")]),
            finish_reason=types.FinishReason.STOP,
        )],
    ))
    client.aio.aclose = AsyncMock()
    return client


def test_protocol_conversion_and_response(settings: Settings, client: MagicMock) -> None:
    provider = GeminiProvider(settings, client=client)
    assert isinstance(provider, LLMProvider)
    messages = [
        Message(role=MessageRole.SYSTEM, content="Be warm."),
        Message(role=MessageRole.USER, content="Hello", metadata={"private": "hidden"}),
        Message(role=MessageRole.ASSISTANT, content="Hi"),
        Message(role=MessageRole.SYSTEM, content="Use Vietnamese."),
        Message(role=MessageRole.USER, content="How are you?"),
    ]
    assert asyncio.run(provider.generate(messages)) == "Xin chào!"
    request = client.aio.models.generate_content.call_args.kwargs
    assert request["model"] == "test-model"
    assert [item.model_dump(exclude_none=True) for item in request["contents"]] == [
        {"role": "user", "parts": [{"text": "Hello"}]},
        {"role": "model", "parts": [{"text": "Hi"}]},
        {"role": "user", "parts": [{"text": "How are you?"}]},
    ]
    assert request["config"].system_instruction == "Be warm.\n\nUse Vietnamese."
    assert request["config"].automatic_function_calling.disable is True


@pytest.mark.parametrize("response", [
    types.GenerateContentResponse(),
    types.GenerateContentResponse(candidates=[types.Candidate()]),
    types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(parts=[types.Part(text="   ")]),
    )]),
    types.GenerateContentResponse(prompt_feedback=types.GenerateContentResponsePromptFeedback(
        block_reason=types.BlockedReason.SAFETY,
    )),
    types.GenerateContentResponse(candidates=[types.Candidate(
        finish_reason=types.FinishReason.SAFETY,
        content=types.Content(parts=[types.Part(text="Blocked partial text")]),
    )]),
])
def test_empty_or_blocked_response(
    settings: Settings, client: MagicMock, response: types.GenerateContentResponse,
) -> None:
    client.aio.models.generate_content.return_value = response
    with pytest.raises(ProviderError):
        asyncio.run(GeminiProvider(settings, client=client).generate([
            Message(role=MessageRole.USER, content="Hello"),
        ]))


def test_visible_text_only(settings: Settings, client: MagicMock) -> None:
    client.aio.models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[
            types.Part(text="internal", thought=True),
            types.Part(text="Xin "), types.Part(text="chào"),
        ]))],
    )
    assert asyncio.run(GeminiProvider(settings, client=client).generate([
        Message(role=MessageRole.USER, content="Hello"),
    ])) == "Xin chào"


@pytest.mark.parametrize(("code", "description"), [
    (401, "authentication"), (403, "permission"), (429, "quota"),
    (504, "timed out"), (500, "failed"),
])
def test_api_errors_no_retry_or_model_fallback(
    settings: Settings, client: MagicMock, code: int, description: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = errors.APIError(code, {"error": {"message": "dummy-secret"}})
    client.aio.models.generate_content.side_effect = error
    with pytest.raises(ProviderError, match=description) as captured:
        asyncio.run(GeminiProvider(settings, client=client).generate([
            Message(role=MessageRole.USER, content="Hello"),
        ]))
    assert captured.value.__cause__ is error
    assert "dummy-secret" not in str(captured.value)
    assert "dummy-secret" not in caplog.text
    client.aio.models.generate_content.assert_awaited_once()
    assert client.aio.models.generate_content.call_args.kwargs["model"] == "test-model"


def test_timeout(settings: Settings, client: MagicMock) -> None:
    settings.request_timeout = 0.01

    async def delayed(**kwargs: object) -> types.GenerateContentResponse:
        await asyncio.sleep(10)
        return types.GenerateContentResponse()

    client.aio.models.generate_content.side_effect = delayed
    with pytest.raises(ProviderError, match="timed out") as captured:
        asyncio.run(GeminiProvider(settings, client=client).generate([
            Message(role=MessageRole.USER, content="Hello"),
        ]))
    assert isinstance(captured.value.__cause__, TimeoutError)
    assert captured.value.diagnostic.error_category == "total_timeout"
    client.aio.models.generate_content.assert_awaited_once()


def test_connection_error(settings: Settings, client: MagicMock) -> None:
    error = ConnectionError("dummy-secret")
    client.aio.models.generate_content.side_effect = error
    with pytest.raises(ProviderError) as captured:
        asyncio.run(GeminiProvider(settings, client=client).generate([
            Message(role=MessageRole.USER, content="Hello"),
        ]))
    assert captured.value.__cause__ is error
    assert "dummy-secret" not in str(captured.value)


def test_owned_client_reused_and_closed(settings: Settings, client: MagicMock) -> None:
    async def exercise() -> None:
        async with GeminiProvider(settings) as provider:
            for _ in range(2):
                await provider.generate([Message(role=MessageRole.USER, content="Hello")])
        await provider.aclose()
        with pytest.raises(ProviderError, match="closed"):
            await provider.generate([])

    with patch("providers.llm_provider.genai.Client", return_value=client) as factory:
        asyncio.run(exercise())
    factory.assert_called_once()
    options = factory.call_args.kwargs["http_options"]
    assert options.timeout == 1000
    assert options.retry_options.attempts == 1
    assert factory.call_args.kwargs["vertexai"] is False
    assert client.aio.models.generate_content.await_count == 2
    client.aio.aclose.assert_awaited_once()
    client.close.assert_called_once()


def test_injected_client_not_closed(settings: Settings, client: MagicMock) -> None:
    asyncio.run(GeminiProvider(settings, client=client).aclose())
    client.aio.aclose.assert_not_awaited()
    client.close.assert_not_called()


@pytest.mark.parametrize("field", ["llm_provider", "llm_model", "gemini_api_key"])
def test_invalid_configuration(settings: Settings, field: str) -> None:
    setattr(settings, field, "" if field == "llm_provider" else None)
    with patch("providers.llm_provider.genai.Client") as factory:
        with pytest.raises(ConfigurationError):
            GeminiProvider(settings)
    factory.assert_not_called()


@pytest.mark.parametrize("messages", [[], [Message(role=MessageRole.SYSTEM, content="Hi")]])
def test_missing_dialog_rejected(
    settings: Settings, client: MagicMock, messages: list[Message],
) -> None:
    with pytest.raises(ProviderError):
        asyncio.run(GeminiProvider(settings, client=client).generate(messages))
    client.aio.models.generate_content.assert_not_called()


@pytest.mark.parametrize(("error", "category", "status"), [
    (ReadTimeout("dummy-secret Authorization: private"), "http_timeout", None),
    (TimeoutError("dummy-secret"), "http_timeout", None),
    (ConnectError("dummy-secret"), "network_error", None),
    (RuntimeError("dummy-secret"), "unknown_error", None),
    *[(errors.APIError(code, {"error": {"message": "dummy-secret"}}), category, code)
      for code, category in [
          (401, "authentication_error"), (403, "authentication_error"),
          (404, "model_or_resource_error"), (429, "rate_limit_error"),
          (408, "http_timeout"), (500, "server_error"), (503, "server_error"),
          (504, "server_error"), (400, "unknown_error"),
      ]],
])
def test_safe_diagnostics(
    settings: Settings, client: MagicMock, error: Exception,
    category: str, status: int | None, tmp_path: Path,
) -> None:
    client.aio.models.generate_content.side_effect = error
    with pytest.raises(ProviderError) as captured:
        asyncio.run(GeminiProvider(settings, client=client).generate([
            Message(role=MessageRole.USER, content="private conversation"),
        ]))
    failure = captured.value
    assert failure.__cause__ is error
    diagnostic = failure.diagnostic
    assert diagnostic is not None
    data = json.loads(diagnostic.to_json())
    assert set(data) == {
        "provider", "error_category", "exception_type", "http_status",
        "operation", "elapsed_ms", "configured_timeout_ms",
    }
    assert data["provider"] == "gemini"
    assert data["error_category"] == category
    assert data["exception_type"] == type(error).__name__
    assert data["http_status"] == status
    assert data["operation"] == "generate"
    assert data["elapsed_ms"] >= 0
    assert data["configured_timeout_ms"] == 1000
    log = (tmp_path / "logs/provider_diagnostics.jsonl").read_text(encoding="utf-8")
    assert len(log.splitlines()) == 1
    assert json.loads(log) == data
    for secret in ("dummy-secret", "Authorization", "private conversation"):
        assert secret not in log
        assert secret not in str(failure)
    client.aio.models.generate_content.assert_awaited_once()


@pytest.mark.parametrize("response", [None, types.GenerateContentResponse()])
def test_response_error_diagnostic(
    settings: Settings, client: MagicMock, response: object,
) -> None:
    client.aio.models.generate_content.return_value = response
    with pytest.raises(ProviderError) as captured:
        asyncio.run(GeminiProvider(settings, client=client).generate([
            Message(role=MessageRole.USER, content="Hello"),
        ]))
    assert captured.value.diagnostic.error_category == "response_error"
    assert captured.value.diagnostic.operation == "extract_response"
    assert captured.value.__cause__ is not None


@pytest.mark.parametrize("failure_point", [
    "shared.diagnostics.Path.mkdir",
    "shared.diagnostics._QuietFileHandler._open",
    "shared.diagnostics._QuietFileHandler.flush",
])
def test_logging_failure_isolation(
    settings: Settings, client: MagicMock, failure_point: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = ConnectError("dummy-secret")
    client.aio.models.generate_content.side_effect = original
    with patch(failure_point, side_effect=OSError("private filesystem error")):
        with pytest.raises(ProviderError) as captured:
            asyncio.run(GeminiProvider(settings, client=client).generate([
                Message(role=MessageRole.USER, content="Hello"),
            ]))
    assert captured.value.__cause__ is original
    assert captured.value.diagnostic.error_category == "network_error"
    output = capsys.readouterr()
    assert output.out == output.err == ""


def test_cleanup_error_does_not_mask_request_error(
    settings: Settings, client: MagicMock, tmp_path: Path,
) -> None:
    original = ConnectError("dummy-secret")
    client.aio.models.generate_content.side_effect = original
    client.aio.aclose.side_effect = RuntimeError("private close error")

    async def exercise() -> None:
        async with GeminiProvider(settings) as provider:
            await provider.generate([Message(role=MessageRole.USER, content="Hello")])

    with patch("providers.llm_provider.genai.Client", return_value=client):
        with pytest.raises(ProviderError) as captured:
            asyncio.run(exercise())
    assert captured.value.__cause__ is original
    records = [json.loads(line) for line in (
        tmp_path / "logs/provider_diagnostics.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    assert [record["operation"] for record in records] == ["generate", "close"]
