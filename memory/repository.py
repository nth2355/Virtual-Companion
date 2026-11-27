"""Atomic local SQLite storage; database contents are not encrypted by default."""

from contextlib import contextmanager
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
from typing import Iterator
from uuid import UUID

from shared.exceptions import MemoryStorageError
from shared.enums import MemoryCategory
from shared.schemas import ConversationSession, MemoryRecord, Message

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _utc(value: datetime) -> str:
    """Reject ambiguous naive dates and normalize aware dates to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timezone-aware timestamps are required.")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


class SQLiteRepository:
    """Own no persistent connection; each operation opens, transacts, and closes.

    Saves accept complete append-only snapshots. Existing message content/order
    cannot be rewritten, and stale snapshots cannot remove stored messages.
    Equal timestamps preserve insertion order via SQLite rowid.
    """

    def __init__(self, database_path: str | Path = "data/companion.db") -> None:
        path = Path(database_path)
        self.database_path = path if path.is_absolute() else PROJECT_ROOT / path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = None
        try:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.database_path)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
        except MemoryStorageError:
            raise
        except Exception as exc:
            raise MemoryStorageError("Conversation storage operation failed.") from exc
        finally:
            if connection is not None:
                connection.close()

    def initialize(self) -> None:
        """Explicitly initialize tables and chronological lookup index."""
        with self._connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, is_active INTEGER NOT NULL CHECK(is_active IN (0, 1)))""")
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, timestamp TEXT NOT NULL, metadata TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE)""")
            db.execute("CREATE INDEX IF NOT EXISTS messages_session_time ON messages(session_id, timestamp)")
            db.execute("""CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY, category TEXT NOT NULL, content TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                source_message_id TEXT NULL,
                is_active INTEGER NOT NULL CHECK(is_active IN (0, 1)))""")
            db.execute("CREATE INDEX IF NOT EXISTS memories_category_updated ON memories(category, updated_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS memories_active_updated ON memories(is_active, updated_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS memories_updated ON memories(updated_at DESC)")

    def create_memory(self, memory: MemoryRecord) -> None:
        """Insert only; duplicate IDs always fail, including identical records."""
        with self._connection() as db:
            record = MemoryRecord.model_validate(memory.model_dump())
            db.execute("INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?)", (
                str(record.id), record.category.value, record.content,
                _utc(record.created_at), _utc(record.updated_at),
                str(record.source_message_id) if record.source_message_id else None,
                int(record.is_active),
            ))

    def get_memory(self, memory_id: UUID) -> MemoryRecord | None:
        """Return None for a missing ID; storage/corruption failures raise."""
        with self._connection() as db:
            row = db.execute("SELECT * FROM memories WHERE id=?", (str(memory_id),)).fetchone()
            return MemoryRecord.model_validate(dict(row)) if row is not None else None

    def list_memories(
        self, *, category: MemoryCategory | None = None, active_only: bool = True,
        search: str | None = None,
    ) -> list[MemoryRecord]:
        """Recent-first retrieval with Unicode casefold substring search, not semantics.

        Source IDs are provenance references, not foreign keys: memories survive
        deletion of conversation history. No content is sent to external services.
        """
        with self._connection() as db:
            category_value = MemoryCategory(category).value if category is not None else None
            if type(active_only) is not bool or (search is not None and not isinstance(search, str)):
                raise ValueError("Invalid memory filter.")
            rows = db.execute("""SELECT * FROM memories
                WHERE (? IS NULL OR category=?) AND (?=0 OR is_active=1)
                ORDER BY updated_at DESC, id""", (category_value, category_value, int(active_only)))
            records = [MemoryRecord.model_validate(dict(row)) for row in rows]
            return [record for record in records
                    if search is None or search.casefold() in record.content.casefold()]

    def update_memory(self, memory_id: UUID, content: str) -> MemoryRecord | None:
        """Explicitly update content and timestamp; never change identity/provenance."""
        with self._connection() as db:
            row = db.execute("SELECT * FROM memories WHERE id=?", (str(memory_id),)).fetchone()
            if row is None:
                return None
            previous = MemoryRecord.model_validate(dict(row))
            updated = MemoryRecord.model_validate({
                **previous.model_dump(), "content": content, "updated_at": datetime.now(UTC),
            })
            db.execute("UPDATE memories SET content=?, updated_at=? WHERE id=?",
                       (updated.content, _utc(updated.updated_at), str(memory_id)))
            return updated

    def set_memory_active(self, memory_id: UUID, is_active: bool) -> MemoryRecord | None:
        """Explicit activation/deactivation; unchanged status is a no-op."""
        with self._connection() as db:
            if type(is_active) is not bool:
                raise ValueError("is_active must be bool.")
            row = db.execute("SELECT * FROM memories WHERE id=?", (str(memory_id),)).fetchone()
            if row is None:
                return None
            record = MemoryRecord.model_validate(dict(row))
            if record.is_active != is_active:
                record.is_active = is_active
                record.updated_at = datetime.now(UTC)
                db.execute("UPDATE memories SET is_active=?, updated_at=? WHERE id=?",
                           (int(is_active), _utc(record.updated_at), str(memory_id)))
            return record

    def delete_memory(self, memory_id: UUID) -> bool:
        """Permanently delete on explicit request; False means the ID was absent."""
        with self._connection() as db:
            return db.execute("DELETE FROM memories WHERE id=?", (str(memory_id),)).rowcount == 1

    def save_session(self, session: ConversationSession) -> None:
        """Atomically save session fields and insert only new, non-conflicting messages."""
        with self._connection() as db:
            snapshot = ConversationSession.model_validate(session.model_dump())
            sid = str(snapshot.id)
            created, updated = _utc(snapshot.created_at), _utc(snapshot.updated_at)
            rows = [(str(m.id), sid, m.role.value, m.content, _utc(m.timestamp),
                     json.dumps(m.metadata, ensure_ascii=False, sort_keys=True, allow_nan=False))
                    for m in snapshot.messages]
            if len({row[0] for row in rows}) != len(rows):
                raise MemoryStorageError("Duplicate message IDs in snapshot.")
            if [row[4] for row in rows] != sorted(row[4] for row in rows):
                raise MemoryStorageError("Message timestamps must be chronological.")
            previous = db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            if previous and (previous["created_at"] != created or previous["updated_at"] > updated
                             or (not previous["is_active"] and snapshot.is_active)):
                raise MemoryStorageError("Stale or conflicting session snapshot.")
            stored = db.execute("SELECT id FROM messages WHERE session_id = ? ORDER BY timestamp, rowid", (sid,)).fetchall()
            if [r["id"] for r in stored] != [row[0] for row in rows[:len(stored)]]:
                raise MemoryStorageError("Saved history cannot be removed or reordered.")
            db.execute("""INSERT INTO sessions VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at, is_active=excluded.is_active""",
                       (sid, created, updated, int(snapshot.is_active)))
            for row in rows:
                existing = db.execute("SELECT id, session_id, role, content, timestamp, metadata FROM messages WHERE id = ?", (row[0],)).fetchone()
                if existing is not None:
                    if tuple(existing) != row:
                        raise MemoryStorageError("Conflicting message ID.")
                else:
                    db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)", row)

    def _load(self, db: sqlite3.Connection, session_id: str) -> ConversationSession | None:
        row = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        messages = [Message(
            id=m["id"], role=m["role"], content=m["content"],
            timestamp=datetime.fromisoformat(m["timestamp"]), metadata=json.loads(m["metadata"]),
        ) for m in db.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp, rowid", (session_id,))]
        session = ConversationSession(
            id=row["id"], created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            is_active=row["is_active"], messages=messages,
        )
        for timestamp in (session.created_at, session.updated_at, *(m.timestamp for m in messages)):
            if timestamp.isoformat(timespec="microseconds") != _utc(timestamp):
                raise MemoryStorageError("Stored timestamps must be UTC.")
        return session

    def load_session(self, session_id: UUID) -> ConversationSession | None:
        """Return a complete session or None if missing; reject corrupt rows."""
        with self._connection() as db:
            return self._load(db, str(session_id))

    def list_sessions(self) -> list[ConversationSession]:
        """Load sessions ordered by recent activity, with deterministic ID ties."""
        with self._connection() as db:
            ids = db.execute("SELECT id FROM sessions ORDER BY updated_at DESC, id").fetchall()
            return [session for row in ids if (session := self._load(db, row["id"])) is not None]

    def end_session(self, session_id: UUID) -> None:
        """Mark a stored session inactive without changing its messages."""
        with self._connection() as db:
            if db.execute("SELECT 1 FROM sessions WHERE id = ?", (str(session_id),)).fetchone() is None:
                raise MemoryStorageError("Session not found.")
            db.execute("UPDATE sessions SET is_active=0, updated_at=? WHERE id=? AND is_active=1",
                       (_utc(datetime.now(UTC)), str(session_id)))

    def delete_session(self, session_id: UUID) -> None:
        """Explicitly delete a session and cascade its messages; missing IDs are harmless."""
        with self._connection() as db:
            db.execute("DELETE FROM sessions WHERE id = ?", (str(session_id),))
