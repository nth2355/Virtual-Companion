"""Verify isolated context snapshots and session mutations."""

from datetime import UTC, datetime

import pytest

from conversation.context_manager import ContextManager
from shared.enums import MessageRole
from shared.exceptions import ConversationError
from shared.schemas import ConversationSession, Message


def test_trim_preserves_system_order_and_original() -> None:
    messages = [Message(role=role, content=str(i)) for i, role in enumerate([
        MessageRole.SYSTEM, MessageRole.USER, MessageRole.SYSTEM,
        MessageRole.ASSISTANT, MessageRole.USER,
    ])]
    session = ConversationSession(messages=messages)
    manager = ContextManager(session, max_messages=2)
    snapshot = manager.snapshot()
    assert [m.content for m in snapshot] == ["0", "2", "3", "4"]
    snapshot[0].content = "changed"
    snapshot.pop()
    assert session.messages[0].content == "0"
    assert len(session.messages) == 5


def test_zero_limit_preserves_only_system() -> None:
    manager = ContextManager(max_messages=0)
    manager.add_messages([Message(role=MessageRole.SYSTEM, content="System"),
                          Message(role=MessageRole.USER, content="User")])
    assert [m.role for m in manager.snapshot()] == [MessageRole.SYSTEM]


def test_add_updates_timestamp_and_rejects_inactive() -> None:
    session = ConversationSession(updated_at=datetime(2000, 1, 1, tzinfo=UTC))
    manager = ContextManager(session)
    before = datetime.now(UTC)
    manager.add_messages([Message(role=MessageRole.USER, content="Hello")])
    assert before <= session.updated_at <= datetime.now(UTC)
    manager.end_session()
    ended = session.updated_at
    with pytest.raises(ConversationError):
        manager.add_messages([Message(role=MessageRole.USER, content="No")])
    manager.end_session()
    assert session.updated_at == ended
    assert len(session.messages) == 1


@pytest.mark.parametrize("limit", [-1, True, 1.5])
def test_invalid_limit(limit: object) -> None:
    with pytest.raises(ConversationError):
        ContextManager(max_messages=limit)
