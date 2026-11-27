"""Coordinate access to short-term and long-term memory."""

from uuid import UUID

from memory.repository import SQLiteRepository
from shared.exceptions import MemoryStorageError
from shared.schemas import ConversationSession


class MemoryManager:
    """Coordinate explicit persistence using an injected initialized repository."""

    def __init__(self, repository: SQLiteRepository) -> None:
        self._repository = repository

    def save_session(self, session: ConversationSession) -> None:
        self._repository.save_session(session)

    def restore_session(self, session_id: UUID) -> ConversationSession:
        session = self._repository.load_session(session_id)
        if session is None:
            raise MemoryStorageError("Session not found.")
        return session

    def list_sessions(self) -> list[ConversationSession]:
        return self._repository.list_sessions()

    def end_session(self, session_id: UUID) -> None:
        self._repository.end_session(session_id)

    def delete_session(self, session_id: UUID) -> None:
        self._repository.delete_session(session_id)
