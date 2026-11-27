"""Define data contracts exchanged between modules."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shared.enums import CompanionState, MemoryCategory, MemoryReviewStatus, MessageRole

MemoryReviewReason = Literal[
    "no_exact_match", "exact_active_duplicate", "unknown_source", "non_user_source",
    "evidence_mismatch", "privacy_signal", "semantic_support_unverified",
    "same_source_different_text", "category_mismatch",
]


class MemoryReviewResult(BaseModel):
    """Immutable review metadata; every status still requires human approval."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    candidate_id: UUID
    status: MemoryReviewStatus
    reason_code: MemoryReviewReason
    related_memory_ids: tuple[UUID, ...] = ()
    requires_human_review: bool = True

    @model_validator(mode="after")
    def enforce_recommendation_invariants(self) -> "MemoryReviewResult":
        if not self.requires_human_review:
            raise ValueError("Review results cannot authorize persistence.")
        if len(set(self.related_memory_ids)) != len(self.related_memory_ids):
            raise ValueError("Related memory IDs must be unique.")
        if self.status == MemoryReviewStatus.CONFLICT:
            raise ValueError("No deterministic contradiction rule is implemented.")
        if self.status == MemoryReviewStatus.NEW:
            if self.reason_code != "no_exact_match" or self.related_memory_ids:
                raise ValueError("Invalid NEW recommendation.")
        elif self.status == MemoryReviewStatus.DUPLICATE:
            if self.reason_code != "exact_active_duplicate" or not self.related_memory_ids:
                raise ValueError("DUPLICATE requires related memory IDs.")
        elif self.reason_code in ("no_exact_match", "exact_active_duplicate"):
            raise ValueError("Invalid REVIEW_REQUIRED reason.")
        if self.reason_code in ("same_source_different_text", "category_mismatch") and not self.related_memory_ids:
            raise ValueError("Relationship review requires related memory IDs.")
        return self


class MemoryCandidate(BaseModel):
    """Immutable pending proposal; validation does not establish semantic truth."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    id: UUID = Field(default_factory=uuid4)
    category: MemoryCategory
    content: str
    source_message_ids: tuple[UUID, ...] = Field(min_length=1)
    evidence: str = Field(max_length=500)
    status: Literal["pending"] = "pending"

    @field_validator("content", "evidence")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        """Trim outer whitespace only, preserving wording and internal spacing."""
        value = value.strip()
        if not value:
            raise ValueError("Candidate text must not be empty.")
        return value

    @field_validator("source_message_ids")
    @classmethod
    def unique_sources(cls, value: tuple[UUID, ...]) -> tuple[UUID, ...]:
        if len(set(value)) != len(value):
            raise ValueError("Duplicate source IDs are not allowed.")
        return value


class Message(BaseModel):
    """Store one conversation message and its associated metadata."""

    id: UUID = Field(default_factory=uuid4)
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def validate_content(cls, content: str) -> str:
        """Reject content without any non-whitespace characters."""
        if not content.strip():
            raise ValueError("Message content must not be empty or whitespace-only.")
        return content


class ConversationSession(BaseModel):
    """Store messages and lifecycle data for a conversation session."""

    id: UUID = Field(default_factory=uuid4)
    messages: list[Message] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    is_active: bool = True


class CompanionStatus(BaseModel):
    """Describe the companion state and its optional current session."""

    state: CompanionState
    session_id: UUID | None = None
    last_updated: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryRecord(BaseModel):
    """An explicitly supplied memory, never an inferred psychological attribute."""

    id: UUID = Field(default_factory=uuid4)
    category: MemoryCategory
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_message_id: UUID | None = None
    is_active: bool = True

    @field_validator("content")
    @classmethod
    def validate_content(cls, content: str) -> str:
        """Reject empty content while preserving the supplied text."""
        return Message.validate_content(content)

    @field_validator("created_at", "updated_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Require aware timestamps and normalize them to UTC."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timezone-aware timestamps are required.")
        return value.astimezone(UTC)
