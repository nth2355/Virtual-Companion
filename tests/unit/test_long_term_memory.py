"""Explicit structured memory lifecycle on temporary SQLite databases."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from memory.long_term import LongTermMemory
from memory.repository import SQLiteRepository
from shared.enums import MemoryCategory
from shared.schemas import MemoryRecord


@pytest.fixture
def service(tmp_path: Path) -> LongTermMemory:
    repository = SQLiteRepository(tmp_path / "test.db")
    repository.initialize()
    return LongTermMemory(repository)


def test_explicit_lifecycle(service: LongTermMemory) -> None:
    source_id = uuid4()
    record = service.add_memory(MemoryCategory.PREFERENCE, "Synthetic preference", source_message_id=source_id)
    assert service.get_memory(record.id) == record
    changed = service.update_memory(record.id, "Changed preference")
    assert changed.id == record.id and changed.created_at == record.created_at
    assert changed.source_message_id == source_id
    assert changed.content == "Changed preference"
    assert changed.updated_at >= record.updated_at
    assert not service.deactivate_memory(record.id).is_active
    assert service.list_memories() == []
    assert len(service.list_memories(active_only=False)) == 1
    assert service.reactivate_memory(record.id).is_active
    assert service.delete_memory(record.id)
    assert service.get_memory(record.id) is None


def test_filters_and_unicode_literal_search(service: LongTermMemory) -> None:
    first = service.add_memory(MemoryCategory.PREFERENCE, "Thích TOÁN và 100%_ chính xác")
    second = service.add_memory(MemoryCategory.GOAL, "Học toán")
    service.deactivate_memory(second.id)
    assert service.list_memories(search="toán") == [first]
    assert len(service.list_memories(search="TOÁN", active_only=False)) == 2
    assert service.list_memories(category=MemoryCategory.PREFERENCE) == [first]
    assert service.list_memories(search="%_") == [first]
    assert service.list_memories(search="' OR 1=1 --") == []


def test_recent_updates_order(tmp_path: Path) -> None:
    repository = SQLiteRepository(tmp_path / "test.db")
    repository.initialize()
    first = MemoryRecord(category="fact", content="First", updated_at=datetime(2020, 1, 1, tzinfo=UTC))
    second = MemoryRecord(category="fact", content="Second", updated_at=first.updated_at + timedelta(days=1))
    repository.create_memory(first)
    repository.create_memory(second)
    service = LongTermMemory(repository)
    assert [m.id for m in service.list_memories()] == [second.id, first.id]
    service.update_memory(first.id, "Updated first")
    assert [m.id for m in service.list_memories()] == [first.id, second.id]


def test_missing_records_are_not_storage_errors(service: LongTermMemory) -> None:
    missing = uuid4()
    assert service.get_memory(missing) is None
    assert service.update_memory(missing, "Changed") is None
    assert service.deactivate_memory(missing) is None
    assert service.reactivate_memory(missing) is None
    assert service.delete_memory(missing) is False


@pytest.mark.parametrize("category,content", [("invalid", "Synthetic"), ("fact", "  ")])
def test_invalid_add(service: LongTermMemory, category: str, content: str) -> None:
    with pytest.raises(ValidationError):
        service.add_memory(category, content)
    assert service.list_memories(active_only=False) == []
