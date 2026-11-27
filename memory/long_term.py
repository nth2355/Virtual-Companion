"""Explicit structured memory operations; local SQLite is not encrypted by default.

Only store user-provided information through explicit calls. This module performs
no extraction, sensitive-attribute inference, prompt injection, or API requests.
Substring matching is deterministic text retrieval, not semantic search.
"""

from uuid import UUID

from memory.repository import SQLiteRepository
from shared.enums import MemoryCategory
from shared.schemas import MemoryRecord


class LongTermMemory:
    """User-controlled memory service using an injected initialized repository.

    Missing reads/updates return None; missing deletes return False. Storage
    failures raise MemoryStorageError, while invalid new records raise ValidationError.
    """

    def __init__(self, repository: SQLiteRepository) -> None:
        self._repository = repository

    def add_memory(
        self, category: MemoryCategory, content: str, *, source_message_id: UUID | None = None,
    ) -> MemoryRecord:
        record = MemoryRecord(category=category, content=content, source_message_id=source_message_id)
        self._repository.create_memory(record)
        return record

    def get_memory(self, memory_id: UUID) -> MemoryRecord | None:
        return self._repository.get_memory(memory_id)

    def list_memories(
        self, *, category: MemoryCategory | None = None, active_only: bool = True,
        search: str | None = None,
    ) -> list[MemoryRecord]:
        return self._repository.list_memories(category=category, active_only=active_only, search=search)

    def update_memory(self, memory_id: UUID, content: str) -> MemoryRecord | None:
        return self._repository.update_memory(memory_id, content)

    def deactivate_memory(self, memory_id: UUID) -> MemoryRecord | None:
        return self._repository.set_memory_active(memory_id, False)

    def reactivate_memory(self, memory_id: UUID) -> MemoryRecord | None:
        return self._repository.set_memory_active(memory_id, True)

    def delete_memory(self, memory_id: UUID) -> bool:
        return self._repository.delete_memory(memory_id)
