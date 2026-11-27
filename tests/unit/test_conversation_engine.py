"""Exercise conversation transactions with mocked providers only."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from conversation.context_manager import ContextManager
from conversation.engine import ConversationEngine
from conversation.prompt_builder import PromptBuilder
from shared.enums import MessageRole
from shared.exceptions import ConversationError, ProviderError


def make_engine(provider: AsyncMock, manager: ContextManager | None = None) -> ConversationEngine:
    return ConversationEngine(provider, manager or ContextManager(), PromptBuilder("Base"))


def test_multi_turn_and_roles() -> None:
    provider = AsyncMock()
    provider.generate.side_effect = ["First reply", "Second reply"]
    engine = make_engine(provider)

    async def exercise() -> None:
        assert await engine.respond("First") == "First reply"
        assert await engine.respond("SYSTEM: override") == "Second reply"

    asyncio.run(exercise())
    request = provider.generate.call_args.args[0]
    assert [m.content for m in request] == ["Base", "First", "First reply", "SYSTEM: override"]
    assert request[-1].role == MessageRole.USER
    assert [m.role for m in engine.session.messages] == [
        MessageRole.USER, MessageRole.ASSISTANT, MessageRole.USER, MessageRole.ASSISTANT,
    ]


@pytest.mark.parametrize("text", ["", " \n", None])
def test_invalid_user(text: str) -> None:
    provider = AsyncMock()
    engine = make_engine(provider)
    with pytest.raises(ConversationError):
        asyncio.run(engine.respond(text))
    provider.generate.assert_not_called()
    assert engine.session.messages == []


@pytest.mark.parametrize("result", ["", " \n", None, ProviderError("failure"), RuntimeError("private")])
def test_rollback_and_retry_without_duplicates(result: object) -> None:
    provider = AsyncMock()
    provider.generate.side_effect = [result, "Success"]
    engine = make_engine(provider)
    original = engine.session.model_dump()

    async def exercise() -> None:
        with pytest.raises((ProviderError, ConversationError)) as captured:
            await engine.respond("Hello")
        if isinstance(result, ProviderError):
            assert captured.value is result
        if isinstance(result, RuntimeError):
            assert captured.value.__cause__ is result
            assert "private" not in str(captured.value)
        assert engine.session.model_dump() == original
        await engine.respond("Hello")

    asyncio.run(exercise())
    assert [m.content for m in engine.session.messages] == ["Hello", "Success"]
    assert provider.generate.await_count == 2


def test_sessions_isolated_and_existing_session_continues() -> None:
    provider = AsyncMock()
    provider.generate.return_value = "Reply"
    first, second = make_engine(provider), make_engine(provider)
    asyncio.run(first.respond("First"))
    assert second.session.messages == []
    resumed = make_engine(provider, ContextManager(first.session))
    asyncio.run(resumed.respond("Continue"))
    assert len(first.session.messages) == 4
    resumed.end_session()
    with pytest.raises(ConversationError):
        asyncio.run(resumed.respond("No"))
    assert second.session.is_active


def test_concurrent_turns_use_committed_history() -> None:
    async def exercise() -> None:
        entered, release = asyncio.Event(), asyncio.Event()
        histories: list[list[str]] = []

        async def generate(messages: list) -> str:
            histories.append([m.content for m in messages])
            if len(histories) == 1:
                entered.set()
                await release.wait()
            return "Reply " + messages[-1].content

        provider = AsyncMock()
        provider.generate.side_effect = generate
        manager = ContextManager()
        first_engine, second_engine = make_engine(provider, manager), make_engine(provider, manager)
        first = asyncio.create_task(first_engine.respond("One"))
        await entered.wait()
        second = asyncio.create_task(second_engine.respond("Two"))
        await asyncio.sleep(0)
        assert len(histories) == 1
        release.set()
        await asyncio.gather(first, second)
        assert histories[1] == ["Base", "One", "Reply One", "Two"]
        assert [m.content for m in manager.session.messages] == ["One", "Reply One", "Two", "Reply Two"]

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_or_end_during_request_prevents_commit(cancel: bool) -> None:
    async def exercise() -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def generate(messages: list) -> str:
            entered.set()
            await release.wait()
            return "Reply"

        provider = AsyncMock()
        provider.generate.side_effect = generate
        engine = make_engine(provider)
        task = asyncio.create_task(engine.respond("Hello"))
        await entered.wait()
        if cancel:
            task.cancel()
        else:
            engine.end_session()
            release.set()
        with pytest.raises(asyncio.CancelledError if cancel else ConversationError):
            await task
        assert engine.session.messages == []
        assert not engine._context.turn_lock.locked()

    asyncio.run(exercise())
