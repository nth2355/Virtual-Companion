"""Manage transient memory for the current session."""

from uuid import UUID

from conversation.context_manager import ContextManager
from memory.manager import MemoryManager


class ShortTermMemory:
    """Explicit save/restore bridge; use the ContextManager shared by the engine.

    Restoration replaces the session rather than appending history. Schedule it
    between turns, before accepting new user input. SQLite calls are synchronous.
    """

    def __init__(self, context_manager: ContextManager, memory_manager: MemoryManager) -> None:
        self._context = context_manager
        self._memory = memory_manager

    async def save_snapshot(self) -> None:
        """Save the full committed history, never the trimmed prompt snapshot."""
        async with self._context.turn_lock:
            self._memory.save_session(self._context.session.model_copy(deep=True))

    async def restore_session(self, session_id: UUID) -> None:
        """Replace the context's session only after a successful load."""
        async with self._context.turn_lock:
            restored = self._memory.restore_session(session_id)
            self._context.session = restored
