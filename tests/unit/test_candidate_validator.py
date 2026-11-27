"""Conservative grounding and privacy review tests using synthetic data."""

from uuid import uuid4

import pytest

from memory.candidate_validator import CandidateValidator
from shared.enums import MemoryCategory
from shared.exceptions import MemoryExtractionError
from shared.schemas import MemoryCandidate, Message


def make_candidate(message: Message, **changes: object) -> MemoryCandidate:
    return MemoryCandidate(**{
        "category": MemoryCategory.PREFERENCE, "content": message.content,
        "evidence": message.content, "source_message_ids": (message.id,), **changes,
    })


def test_valid_candidate() -> None:
    message = Message(role="user", content="Tôi thích violin.")
    assert CandidateValidator().validate(make_candidate(message), [message]) is None


@pytest.mark.parametrize("case,reason", [
    ("unknown", "unknown_source"), ("assistant", "non_user_source"),
    ("unsupported", "evidence_mismatch"), ("paraphrase", "semantic_support_unverified"),
])
def test_grounding_review(case: str, reason: str) -> None:
    message = Message(role="assistant" if case == "assistant" else "user", content="Tôi thích violin.")
    changes = {}
    if case == "unknown":
        changes["source_message_ids"] = (uuid4(),)
    if case == "unsupported":
        changes["evidence"] = "Invented quote"
    if case == "paraphrase":
        changes["content"] = "Người dùng thích violin."
    assert CandidateValidator().validate(make_candidate(message, **changes), [message]) == reason


@pytest.mark.parametrize("text", ["password: SYNTHETIC_PLACEHOLDER", "Email: example@example.invalid"])
def test_privacy_signal_is_only_a_review_flag(text: str) -> None:
    message = Message(role="user", content=text)
    assert CandidateValidator().validate(make_candidate(message), [message]) == "privacy_signal"


@pytest.mark.parametrize("field,value", [("evidence", ""), ("content", 12), ("source_message_ids", ())])
def test_bypassed_schema_is_revalidated(field: str, value: object) -> None:
    message = Message(role="user", content="Synthetic")
    candidate = make_candidate(message).model_copy(update={field: value})
    with pytest.raises(MemoryExtractionError) as captured:
        CandidateValidator().validate(candidate, [message])
    assert captured.value.__cause__ is not None


def test_ambiguous_source_ids() -> None:
    message = Message(role="user", content="Synthetic")
    with pytest.raises(MemoryExtractionError):
        CandidateValidator().validate(make_candidate(message), [message, message])
