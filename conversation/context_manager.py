"""Assemble and manage context for the current conversation."""

import asyncio
from datetime import UTC, datetime
from typing import Sequence

from shared.enums import MessageRole
from shared.exceptions import ConversationError
from shared.schemas import ConversationSession, Message


class ContextManager:
    """Own one session; share this manager between engines using that session."""

    def __init__(
        self, session: ConversationSession | None = None, *, max_messages: int = 20,
    ) -> None:
        if type(max_messages) is not int or max_messages < 0:
            raise ConversationError("max_messages must be a non-negative integer.")
        self.session = session if session is not None else ConversationSession()
        self.max_messages = max_messages
        self.turn_lock = asyncio.Lock()

    def require_active(self) -> None:
        """Reject mutations of an ended session."""
        if not self.session.is_active:
            raise ConversationError("Conversation session has ended.")

    def snapshot(self) -> list[Message]:
        """Copy all system messages and the last N others in insertion order.

        The limit excludes system messages and does not prune stored history.
        """
        messages = self.session.messages
        recent = [i for i, message in enumerate(messages) if message.role != MessageRole.SYSTEM]
        keep = set(recent[-self.max_messages:]) if self.max_messages else set()
        return [message.model_copy(deep=True) for i, message in enumerate(messages)
                if message.role == MessageRole.SYSTEM or i in keep]

    def add_messages(self, messages: Sequence[Message]) -> None:
        """Append a validated batch without awaits; callers serialize whole turns."""
        self.require_active()
        copies = [Message.model_validate(message.model_dump()) for message in messages]
        if copies:
            self.session.messages.extend(copies)
            self.session.updated_at = datetime.now(UTC)

    def end_session(self) -> None:
        """Mark the session inactive; an in-flight turn cannot commit afterward."""
        if self.session.is_active:
            self.session.is_active = False
            self.session.updated_at = datetime.now(UTC)
