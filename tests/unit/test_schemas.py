"""Verify schema validation, defaults, isolation, and JSON round trips."""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ValidationError

from shared.enums import CompanionState, MessageRole
from shared.schemas import CompanionStatus, ConversationSession, Message


def test_memory_record_defaults_and_serialization() -> None:
    from shared.schemas import MemoryRecord
    first = MemoryRecord(category="fact", content="Synthetic fact")
    second = MemoryRecord(category="fact", content="Synthetic fact")
    assert isinstance(first.id, UUID) and first.id != second.id
    assert first.source_message_id is None and first.is_active
    assert first.created_at.utcoffset() == first.updated_at.utcoffset() == timedelta(0)
    assert MemoryRecord.model_validate_json(first.model_dump_json()) == first


@pytest.mark.parametrize("data", [
    {"content": ""}, {"content": " \n"}, {"category": "invalid"},
    {"created_at": datetime(2025, 1, 1)}, {"updated_at": datetime(2025, 1, 1)},
])
def test_invalid_memory_record(data: dict) -> None:
    from shared.schemas import MemoryRecord
    with pytest.raises(ValidationError):
        MemoryRecord(**{"category": "fact", "content": "Synthetic", **data})


def test_message_generates_unique_uuid() -> None:
    first = Message(role=MessageRole.USER, content="Hello")
    second = Message(role=MessageRole.USER, content="Hello")
    assert isinstance(first.id, UUID)
    assert first.id.version == 4
    assert first.id != second.id


@pytest.mark.parametrize("content", ["", " ", "\t\n\r", "\u2003\u00a0"])
def test_message_rejects_blank_content(content: str) -> None:
    with pytest.raises(ValidationError, match="content"):
        Message(role=MessageRole.USER, content=content)


@pytest.mark.parametrize("role", list(MessageRole))
def test_message_preserves_role_and_content(role: MessageRole) -> None:
    message = Message(role=role, content="  Xin chào!\n")
    assert message.role is role
    assert message.content == "  Xin chào!\n"


def test_default_timestamps_are_current_utc() -> None:
    before = datetime.now(UTC)
    message = Message(role=MessageRole.USER, content="Hello")
    session = ConversationSession()
    status = CompanionStatus(state=CompanionState.IDLE)
    after = datetime.now(UTC)
    for timestamp in (
        message.timestamp, session.created_at, session.updated_at, status.last_updated
    ):
        assert timestamp.tzinfo is not None
        assert timestamp.utcoffset() == timedelta(0)
        assert before <= timestamp <= after


def test_message_metadata_is_independent() -> None:
    first = Message(role=MessageRole.USER, content="First")
    second = Message(role=MessageRole.USER, content="Second")
    assert first.metadata is not second.metadata
    first.metadata["source"] = "microphone"
    assert second.metadata == {}


def test_session_messages_are_independent() -> None:
    first = ConversationSession()
    second = ConversationSession()
    assert first.messages is not second.messages
    first.messages.append(Message(role=MessageRole.USER, content="Hello"))
    assert second.messages == []


def test_session_defaults() -> None:
    session = ConversationSession()
    assert isinstance(session.id, UUID)
    assert session.id.version == 4
    assert session.id != ConversationSession().id
    assert session.messages == []
    assert session.is_active is True
    assert session.created_at <= session.updated_at


def test_appending_message_does_not_update_session_timestamp() -> None:
    original = datetime(2020, 1, 1, tzinfo=UTC)
    session = ConversationSession(updated_at=original)
    session.messages.append(Message(role=MessageRole.USER, content="Hello"))
    assert session.updated_at == original


@pytest.mark.parametrize("state", list(CompanionState))
def test_status_accepts_state_and_session(state: CompanionState) -> None:
    session_id = uuid4()
    status = CompanionStatus(state=state, session_id=session_id)
    assert status.state is state
    assert status.session_id == session_id


def test_status_allows_no_session() -> None:
    assert CompanionStatus(state=CompanionState.IDLE).session_id is None
    assert CompanionStatus(state=CompanionState.IDLE, session_id=None).session_id is None


@pytest.mark.parametrize("model_type", [Message, ConversationSession, CompanionStatus])
def test_json_round_trip(model_type: type[BaseModel]) -> None:
    message = Message(
        role=MessageRole.USER, content="Xin chào", metadata={"source": "voice"}
    )
    session = ConversationSession(messages=[message])
    models = {
        Message: message,
        ConversationSession: session,
        CompanionStatus: CompanionStatus(
            state=CompanionState.LISTENING, session_id=session.id
        ),
    }
    original = models[model_type]
    restored = model_type.model_validate_json(original.model_dump_json())
    assert restored == original


def test_invalid_role_state_and_session_id_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "unknown", "content": "Hello"})
    with pytest.raises(ValidationError):
        CompanionStatus.model_validate({"state": "unknown"})
    with pytest.raises(ValidationError):
        CompanionStatus.model_validate({"state": "idle", "session_id": "invalid"})
