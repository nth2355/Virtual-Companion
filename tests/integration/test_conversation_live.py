"""Opt-in two-turn Gemini check; not a general memory or performance benchmark."""

import asyncio
import os
import re
from time import perf_counter
import unicodedata
from unittest.mock import AsyncMock, patch

import pytest

from config.settings import Settings
from conversation.context_manager import ContextManager
from conversation.engine import ConversationEngine
from conversation.prompt_builder import PromptBuilder
from providers.llm_provider import GeminiProvider
from shared.enums import MessageRole
from shared.exceptions import ProviderError


def _require(condition: bool, description: str) -> None:
    """Fail without pytest introspection exposing conversation contents."""
    if not condition:
        pytest.fail(description, pytrace=False)


@pytest.mark.skipif(
    os.getenv("RUN_GEMINI_INTEGRATION") != "1",
    reason="Live conversation test requires explicit opt-in.",
)
def test_live_two_turn_conversation(capsys: pytest.CaptureFixture[str]) -> None:
    timings: list[float] = []

    async def exercise() -> None:
        settings = Settings()
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
            pytest.skip("GEMINI_API_KEY is not configured.")
        if not settings.llm_model:
            pytest.fail("LLM_MODEL must be configured.", pytrace=False)

        manager = ContextManager()
        prompts = PromptBuilder()
        questions = ["Tôi vừa thi xong môn Toán.", "Tôi vừa nói mình thi môn gì?"]
        replies: list[str] = []
        async with GeminiProvider(settings) as provider:
            # Observe the real method; every call still delegates to Gemini exactly once.
            with patch.object(provider, "generate", new=AsyncMock(wraps=provider.generate)) as spy:
                engine = ConversationEngine(provider, manager, prompts)
                for question in questions:
                    started = perf_counter()
                    try:
                        reply = await engine.respond(question)
                    finally:
                        timings.append(perf_counter() - started)
                    _require(isinstance(reply, str) and bool(reply.strip()), "Empty assistant response.")
                    replies.append(reply)

                _require(spy.await_count == 2, "Expected exactly two provider calls.")
                messages = engine.session.messages
                _require(len(messages) == 4, "Expected four session messages.")
                _require([message.role for message in messages] == [
                    MessageRole.USER, MessageRole.ASSISTANT,
                    MessageRole.USER, MessageRole.ASSISTANT,
                ], "Incorrect session role order.")
                _require([messages[0].content, messages[2].content] == questions,
                         "User messages were not preserved.")
                _require([messages[1].content, messages[3].content] == replies,
                         "Assistant messages differ from live responses.")
                _require(engine.session.is_active, "Session unexpectedly ended.")
                second_context = spy.await_args_list[1].args[0]
                _require(second_context[0].role == MessageRole.SYSTEM,
                         "System instruction missing.")
                _require(second_context[1:3] == messages[:2],
                         "Second turn did not receive the first turn's context.")
                _require(second_context[-1].role == MessageRole.USER
                         and second_context[-1].content == questions[1],
                         "Second question missing from context.")
                normalized = unicodedata.normalize("NFC", replies[1]).casefold()
                _require(re.search(r"\btoán\b", normalized) is not None,
                         "Second response did not mention the expected subject.")

    try:
        asyncio.run(exercise())
    except ProviderError as exc:
        details = exc.diagnostic.to_json() if exc.diagnostic else "Safe diagnostics unavailable."
        pytest.fail(details, pytrace=False)
    except Exception:
        # Never render third-party exception messages, chains, or local variables.
        pytest.fail("Conversation integration failed outside provider diagnostics.", pytrace=False)
    finally:
        if timings:
            with capsys.disabled():
                for index, elapsed in enumerate(timings, start=1):
                    print(f"Turn {index} elapsed: {elapsed:.3f} s")
                label = "Total two-turn time" if len(timings) == 2 else "Total attempted turn time"
                print(f"{label}: {sum(timings):.3f} s")
