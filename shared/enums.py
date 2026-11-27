"""Define shared enumerations for domain states and categories."""

from enum import Enum


class CompanionState(str, Enum):
    """Represent the companion's current interaction state."""

    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    ERROR = "error"


class MessageRole(str, Enum):
    """Identify the author role of a conversation message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class MemoryCategory(str, Enum):
    """Categories of explicitly supplied, structured memories."""

    FACT = "fact"
    PREFERENCE = "preference"
    INTERACTION_PREFERENCE = "interaction_preference"
    EVENT = "event"
    GOAL = "goal"


class MemoryReviewStatus(str, Enum):
    """Non-executable review recommendations, never persistence approval."""

    NEW = "new"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"
    REVIEW_REQUIRED = "review_required"
