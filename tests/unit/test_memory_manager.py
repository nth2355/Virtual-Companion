"""Test persistence coordination without external services."""

from pathlib import Path
from uuid import uuid4

import pytest

from memory.manager import MemoryManager
from memory.repository import SQLiteRepository
from shared.exceptions import MemoryStorageError
from shared.schemas import ConversationSession


def test_manager_lifecycle(tmp_path: Path) -> None:
    repository = SQLiteRepository(tmp_path / "test.db")
    repository.initialize()
    manager = MemoryManager(repository)
    session = ConversationSession()
    manager.save_session(session)
    assert manager.restore_session(session.id) == session
    assert manager.list_sessions() == [session]
    manager.end_session(session.id)
    assert not manager.restore_session(session.id).is_active
    manager.delete_session(session.id)
    with pytest.raises(MemoryStorageError):
        manager.restore_session(session.id)
    with pytest.raises(MemoryStorageError):
        manager.end_session(uuid4())
