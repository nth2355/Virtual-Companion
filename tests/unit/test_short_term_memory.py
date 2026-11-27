"""Verify full snapshot save and replacement restoration through a context manager."""

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from conversation.context_manager import ContextManager
from memory.manager import MemoryManager
from memory.repository import SQLiteRepository
from memory.short_term import ShortTermMemory
from shared.exceptions import ConversationError, MemoryStorageError
from shared.schemas import Message


@pytest.mark.parametrize("active", [True, False])
def test_snapshot_restore_without_duplicates(tmp_path: Path, active: bool) -> None:
    repository = SQLiteRepository(tmp_path / "test.db")
    repository.initialize()
    context = ContextManager(max_messages=1)
    context.add_messages([Message(role="user", content="Synthetic question"),
                          Message(role="assistant", content="Synthetic answer")])
    if not active:
        context.end_session()
    original = context.session.model_copy(deep=True)
    adapter = ShortTermMemory(context, MemoryManager(repository))
    asyncio.run(adapter.save_snapshot())
    context.session.messages.clear()
    asyncio.run(adapter.restore_session(original.id))
    asyncio.run(adapter.restore_session(original.id))
    assert context.session == original
    assert len(context.session.messages) == 2
    if not active:
        with pytest.raises(ConversationError):
            context.add_messages([Message(role="user", content="No")])
    with pytest.raises(MemoryStorageError):
        asyncio.run(adapter.restore_session(uuid4()))
    assert context.session == original


def test_save_waits_for_turn_lock(tmp_path: Path) -> None:
    repository = SQLiteRepository(tmp_path / "test.db")
    repository.initialize()
    context = ContextManager()
    adapter = ShortTermMemory(context, MemoryManager(repository))

    async def exercise() -> None:
        async with context.turn_lock:
            task = asyncio.create_task(adapter.save_snapshot())
            await asyncio.sleep(0)
            assert not task.done()
            context.add_messages([Message(role="user", content="Committed")])
        await task

    asyncio.run(exercise())
    assert repository.load_session(context.session.id) == context.session
