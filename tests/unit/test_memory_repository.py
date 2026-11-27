"""SQLite persistence tests using temporary databases and synthetic messages."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
from uuid import uuid4

import pytest

from memory.repository import SQLiteRepository
from shared.exceptions import MemoryStorageError
from shared.schemas import ConversationSession, Message
from shared.schemas import MemoryRecord


@pytest.fixture
def repository(tmp_path: Path) -> SQLiteRepository:
    repository = SQLiteRepository(tmp_path / "test.db")
    repository.initialize()
    return repository


def sample() -> ConversationSession:
    time = datetime(2025, 1, 1, tzinfo=UTC)
    return ConversationSession(created_at=time, updated_at=time, messages=[
        Message(role=role, content="Synthetic " + role, timestamp=time,
                metadata={"nested": [1, True, None], "text": "Tiếng Việt"})
        for role in ("system", "user", "assistant")
    ])


def test_schema_and_foreign_keys(repository: SQLiteRepository) -> None:
    repository.initialize()
    with repository._connection() as db:
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert db.execute("SELECT name FROM sqlite_master WHERE name='messages_session_time'").fetchone()
    with pytest.raises(MemoryStorageError) as captured:
        with repository._connection() as db:
            db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                       (str(uuid4()), str(uuid4()), "user", "test", "2025", "{}"))
    assert isinstance(captured.value.__cause__, sqlite3.IntegrityError)


def test_roundtrip_restart_order_and_idempotence(repository: SQLiteRepository) -> None:
    session = sample()
    repository.save_session(session)
    repository.save_session(session)
    restored = SQLiteRepository(repository.database_path).load_session(session.id)
    assert restored == session
    assert [m.id for m in restored.messages] == [m.id for m in session.messages]
    with repository._connection() as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 3
        assert db.execute("SELECT timestamp FROM messages LIMIT 1").fetchone()[0].endswith("+00:00")


def test_append(repository: SQLiteRepository) -> None:
    session = sample()
    repository.save_session(session)
    session.messages.append(Message(role="user", content="next"))
    session.updated_at = datetime.now(UTC)
    repository.save_session(session)
    assert repository.load_session(session.id) == session


@pytest.mark.parametrize("conflict", ["content", "session", "duplicate", "removed", "order"])
def test_conflicts_rollback(repository: SQLiteRepository, conflict: str) -> None:
    original = sample()
    repository.save_session(original)
    changed = original.model_copy(deep=True)
    changed.updated_at = datetime.now(UTC)
    if conflict == "content":
        changed.messages[-1].content = "conflict"
    elif conflict == "session":
        changed.id = uuid4()
    elif conflict == "duplicate":
        changed.messages.append(changed.messages[0])
    elif conflict == "removed":
        changed.messages.pop()
    else:
        changed.messages.reverse()
    with pytest.raises(MemoryStorageError):
        repository.save_session(changed)
    assert repository.load_session(original.id) == original
    assert len(repository.list_sessions()) == 1


def test_database_failure_rolls_back_whole_snapshot(repository: SQLiteRepository) -> None:
    session = sample()
    with repository._connection() as db:
        db.execute("""CREATE TRIGGER reject_assistant BEFORE INSERT ON messages
            WHEN NEW.role='assistant' BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(MemoryStorageError) as captured:
        repository.save_session(session)
    assert isinstance(captured.value.__cause__, sqlite3.DatabaseError)
    assert repository.load_session(session.id) is None
    with repository._connection() as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 0


def test_multiple_sessions_listing_end_delete(repository: SQLiteRepository) -> None:
    first, second = sample(), sample()
    second.updated_at += timedelta(days=1)
    repository.save_session(first)
    repository.save_session(second)
    assert [s.id for s in repository.list_sessions()] == [second.id, first.id]
    repository.end_session(first.id)
    ended = repository.load_session(first.id)
    assert not ended.is_active
    assert ended.messages == first.messages
    repository.end_session(first.id)
    assert repository.load_session(first.id) == ended
    repository.delete_session(first.id)
    assert repository.load_session(first.id) is None
    assert repository.load_session(second.id) == second
    with repository._connection() as db:
        assert db.execute("SELECT count(*) FROM messages WHERE session_id=?", (str(first.id),)).fetchone()[0] == 0


@pytest.mark.parametrize("column,value", [("metadata", "not json"), ("role", "invalid"),
                                          ("timestamp", "invalid"), ("content", "   ")])
def test_corrupt_data(repository: SQLiteRepository, column: str, value: str) -> None:
    session = sample()
    repository.save_session(session)
    # Column identifiers come only from this fixed test parameter set.
    with repository._connection() as db:
        db.execute(f"UPDATE messages SET {column}=? WHERE id=?", (value, str(session.messages[0].id)))
    with pytest.raises(MemoryStorageError) as captured:
        repository.load_session(session.id)
    assert captured.value.__cause__ is not None


def test_path_independent_of_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from memory import repository as module
    # Substitute a temporary project root; never initialize production storage.
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.chdir(tmp_path)
    repository = SQLiteRepository()
    assert repository.database_path == tmp_path / "project/data/companion.db"
    repository.initialize()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    session = sample()
    SQLiteRepository().save_session(session)
    assert repository.load_session(session.id) == session


def test_invalid_database_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.db"
    path.write_bytes(b"not a SQLite database" * 30)
    with pytest.raises(MemoryStorageError):
        SQLiteRepository(path).initialize()


def test_invalid_metadata_and_naive_timestamp(repository: SQLiteRepository) -> None:
    session = sample()
    session.messages[0].metadata = {"bad": object()}
    with pytest.raises(MemoryStorageError):
        repository.save_session(session)
    assert repository.load_session(session.id) is None
    session = sample()
    session.messages[0].timestamp = datetime(2025, 1, 1)
    with pytest.raises(MemoryStorageError):
        repository.save_session(session)


def test_non_utc_normalized(repository: SQLiteRepository) -> None:
    from datetime import timezone
    session = sample()
    session.messages[0].timestamp = session.messages[0].timestamp.astimezone(timezone(timedelta(hours=7)))
    repository.save_session(session)
    loaded = repository.load_session(session.id)
    assert loaded == session
    assert loaded.messages[0].timestamp.utcoffset() == timedelta(0)


def test_memory_roundtrip_duplicate_and_restart(repository: SQLiteRepository) -> None:
    record = MemoryRecord(category="fact", content="Synthetic", source_message_id=uuid4())
    repository.create_memory(record)
    assert SQLiteRepository(repository.database_path).get_memory(record.id) == record
    with pytest.raises(MemoryStorageError) as captured:
        repository.create_memory(record.model_copy(update={"content": "Conflict"}))
    assert isinstance(captured.value.__cause__, sqlite3.IntegrityError)
    assert repository.get_memory(record.id) == record


def test_memory_update_failure_rollback(repository: SQLiteRepository) -> None:
    record = MemoryRecord(category="goal", content="Synthetic")
    repository.create_memory(record)
    with repository._connection() as db:
        db.execute("""CREATE TRIGGER reject_memory AFTER UPDATE ON memories
            BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(MemoryStorageError) as captured:
        repository.update_memory(record.id, "Changed")
    assert isinstance(captured.value.__cause__, sqlite3.DatabaseError)
    assert repository.get_memory(record.id) == record


def test_memory_invalid_update_and_corruption(repository: SQLiteRepository) -> None:
    record = MemoryRecord(category="fact", content="Synthetic")
    repository.create_memory(record)
    with pytest.raises(MemoryStorageError):
        repository.update_memory(record.id, "   ")
    assert repository.get_memory(record.id) == record
    with repository._connection() as db:
        db.execute("UPDATE memories SET category=? WHERE id=?", ("invalid", str(record.id)))
    with pytest.raises(MemoryStorageError) as captured:
        repository.get_memory(record.id)
    assert captured.value.__cause__ is not None


def test_existing_database_additive_initialization(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, is_active INTEGER NOT NULL)")
        db.execute("CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, timestamp TEXT NOT NULL, metadata TEXT NOT NULL, FOREIGN KEY(session_id) REFERENCES sessions(id))")
    repository = SQLiteRepository(path)
    session = sample()
    repository.save_session(session)
    repository.initialize()
    repository.initialize()
    assert repository.load_session(session.id) == session
    record = MemoryRecord(category="event", content="Synthetic", source_message_id=session.messages[0].id)
    repository.create_memory(record)
    assert repository.get_memory(record.id) == record
    with repository._connection() as db:
        indexes = {row[1] for row in db.execute("PRAGMA index_list(memories)")}
        assert {"memories_category_updated", "memories_active_updated", "memories_updated"} <= indexes
