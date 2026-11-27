"""Adapt the asynchronous Gemini SDK to the shared LLM contract."""

import asyncio
from time import monotonic
from types import TracebackType
from typing import Self, Sequence

from google import genai
from google.genai import errors, types
from httpx2 import TimeoutException, TransportError

from config.settings import Settings
from shared.diagnostics import ErrorCategory, Operation, ProviderDiagnostic, persist_diagnostic
from shared.enums import MessageRole
from shared.exceptions import ConfigurationError, ProviderError
from shared.schemas import Message


def _convert_messages(
    messages: Sequence[Message],
) -> tuple[list[types.Content], types.GenerateContentConfig]:
    """Preserve dialog order and combine system messages in their original order."""
    contents: list[types.Content] = []
    instructions: list[str] = []
    for message in messages:
        if message.role == MessageRole.SYSTEM:
            instructions.append(message.content)
        else:
            role = "user" if message.role == MessageRole.USER else "model"
            contents.append(types.Content(
                role=role, parts=[types.Part.from_text(text=message.content)]
            ))
    if not contents:
        raise ProviderError("Gemini requires at least one conversation message.")
    return contents, types.GenerateContentConfig(
        system_instruction="\n\n".join(instructions) if instructions else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _extract_text(response: types.GenerateContentResponse) -> str:
    """Reject blocked or empty responses and extract only visible text."""
    feedback = response.prompt_feedback
    if feedback and feedback.block_reason not in (
        None, types.BlockedReason.BLOCKED_REASON_UNSPECIFIED,
    ):
        raise ProviderError("Gemini blocked the request.")
    if not response.candidates:
        raise ProviderError("Gemini returned no response candidates.")
    candidate = response.candidates[0]
    if candidate.finish_reason not in (
        None, types.FinishReason.STOP, types.FinishReason.MAX_TOKENS,
    ):
        raise ProviderError("Gemini blocked or could not complete the response.")
    parts = candidate.content.parts if candidate.content else None
    text = "".join(part.text for part in (parts or []) if part.text and not part.thought)
    if not text.strip():
        raise ProviderError("Gemini returned an empty text response.")
    return text


def _api_error_message(error: errors.APIError) -> str:
    """Describe API failures without copying remote messages or credentials."""
    if error.code in (401, 403):
        return "Gemini authentication or permission denied."
    if error.code == 429:
        return "Gemini rate limit or quota exceeded; no retry was attempted."
    if error.code in (408, 504):
        return "Gemini request timed out."
    return "Gemini API request failed."


def _classify_error(
    error: Exception, operation: Operation, total_expired: bool,
) -> tuple[ErrorCategory, int | None]:
    """Classify verified SDK/transport types without inspecting remote text."""
    if total_expired:
        return "total_timeout", None
    if isinstance(error, (TimeoutException, TimeoutError)):
        return "http_timeout", None
    if isinstance(error, errors.APIError):
        status = error.code if type(error.code) is int else None
        if status in (401, 403):
            return "authentication_error", status
        if status == 429:
            return "rate_limit_error", status
        if status == 404:
            return "model_or_resource_error", status
        if status == 408:
            return "http_timeout", status
        if status is not None and 500 <= status <= 599:
            return "server_error", status
        return "unknown_error", status
    if isinstance(error, (TransportError, ConnectionError)):
        return "network_error", None
    if operation == "extract_response":
        return "response_error", None
    return "unknown_error", None


class GeminiProvider:
    """Implement LLMProvider; injected clients remain owned by the caller."""

    def __init__(self, settings: Settings, *, client: genai.Client | None = None) -> None:
        started = monotonic()
        if settings.llm_provider != "gemini":
            raise ConfigurationError("GeminiProvider requires llm_provider='gemini'.")
        if not settings.llm_model or not settings.llm_model.strip():
            raise ConfigurationError("GeminiProvider requires an explicit llm_model.")
        self._model = settings.llm_model
        self._timeout = settings.request_timeout
        self._owns_client = client is None
        self._closed = False
        if client is None:
            key = settings.gemini_api_key
            if key is None or not key.get_secret_value().strip():
                raise ConfigurationError("GeminiProvider requires gemini_api_key.")
            try:
                client = genai.Client(
                    api_key=key.get_secret_value(),
                    vertexai=False,
                    http_options=types.HttpOptions(
                        timeout=max(1, int(self._timeout * 1000)),
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
            except Exception as exc:
                raise self._failure(exc, "initialize", started) from exc
        self._client = client

    def _failure(
        self, error: Exception, operation: Operation, started: float,
        *, total_expired: bool = False,
    ) -> ProviderError:
        """Attach and persist one safe diagnostic at the provider boundary."""
        category, status = _classify_error(error, operation, total_expired)
        messages = {
            "total_timeout": "Gemini request timed out.",
            "http_timeout": "Gemini HTTP request timed out.",
            "authentication_error": "Gemini authentication or permission denied.",
            "rate_limit_error": "Gemini rate limit or quota exceeded; no retry was attempted.",
            "model_or_resource_error": "Gemini model or resource unavailable.",
            "server_error": "Gemini server request failed.",
            "network_error": "Gemini network connection failed.",
            "response_error": "Gemini returned an invalid or unusable response.",
            "unknown_error": "Gemini operation failed.",
        }
        message = _api_error_message(error) if isinstance(error, errors.APIError) else messages[category]
        failure = ProviderError(message)
        failure.diagnostic = ProviderDiagnostic(
            provider="gemini", error_category=category,
            exception_type=type(error).__name__, http_status=status,
            operation=operation, elapsed_ms=round((monotonic() - started) * 1000, 3),
            configured_timeout_ms=self._timeout * 1000,
        )
        persist_diagnostic(failure.diagnostic)
        return failure

    async def generate(self, messages: Sequence[Message]) -> str:
        """Return Gemini reply text for the history, using only the configured model."""
        if self._closed:
            raise ProviderError("GeminiProvider is closed.")
        started = monotonic()
        operation: Operation = "convert_messages"
        deadline: asyncio.Timeout | None = None
        try:
            contents, config = _convert_messages(messages)
            operation = "generate"
            deadline = asyncio.timeout(self._timeout)
            async with deadline:
                response = await self._client.aio.models.generate_content(
                    model=self._model, contents=contents, config=config,
                )
            operation = "extract_response"
            return _extract_text(response)
        except Exception as exc:
            raise self._failure(
                exc, operation, started,
                total_expired=deadline is not None and deadline.expired(),
            ) from exc

    async def aclose(self) -> None:
        """Close owned SDK resources once; leave injected clients to their owner."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            started = monotonic()
            try:
                try:
                    await self._client.aio.aclose()
                finally:
                    self._client.close()
            except Exception as exc:
                raise self._failure(exc, "close", started) from exc

    async def __aenter__(self) -> Self:
        """Enter the provider's asynchronous resource scope."""
        if self._closed:
            raise ProviderError("GeminiProvider is closed.")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release owned SDK resources on scope exit."""
        try:
            await self.aclose()
        except ProviderError:
            if exc_value is None:
                raise
            # Cleanup has its own diagnostic; preserve the original operation error.
