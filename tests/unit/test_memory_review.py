"""Review recommendations are immutable metadata, never executable approval."""

from unittest.mock import patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

from memory.candidate_validator import CandidateValidator
from memory.memory_comparator import MemoryComparator
from memory.review_manager import MemoryReviewManager
from shared.enums import MemoryCategory, MemoryReviewStatus
from shared.exceptions import MemoryExtractionError
from shared.schemas import MemoryCandidate, MemoryRecord, MemoryReviewResult, Message


def test_review_is_read_only_and_independent() -> None:
    source = Message(role="user", content="Tôi thích violin.")
    candidate = MemoryCandidate(category=MemoryCategory.PREFERENCE, content=source.content,
                                evidence=source.content, source_message_ids=(source.id,))
    record = MemoryRecord(category="preference", content=source.content)
    before = (candidate.model_dump(), record.model_dump(), source.model_dump())
    manager = MemoryReviewManager(CandidateValidator(), MemoryComparator())
    with patch("sqlite3.connect", side_effect=AssertionError("No storage")) as storage, \
         patch("providers.llm_provider.GeminiProvider.generate", side_effect=AssertionError("No API")) as llm:
        duplicate = manager.review(candidate, [source], [record])
        new = manager.review(candidate, [source], [])
        missing = manager.review(candidate, [], [record])
        storage.assert_not_called()
        llm.assert_not_called()
    assert duplicate.status == MemoryReviewStatus.DUPLICATE
    assert new.status == MemoryReviewStatus.NEW and new.reason_code == "no_exact_match"
    assert missing.status == MemoryReviewStatus.REVIEW_REQUIRED and missing.reason_code == "unknown_source"
    assert all(r.requires_human_review for r in (duplicate, new, missing))
    assert before == (candidate.model_dump(), record.model_dump(), source.model_dump())
    assert source.content not in duplicate.model_dump_json()
    assert MemoryReviewResult.model_validate_json(duplicate.model_dump_json()) == duplicate
    with pytest.raises(ValidationError):
        duplicate.requires_human_review = False


@pytest.mark.parametrize("changes", [
    {"requires_human_review": False}, {"requires_human_review": "true"},
    {"reason_code": "raw private text"}, {"unknown": "value"},
    {"status": MemoryReviewStatus.DUPLICATE, "reason_code": "exact_active_duplicate"},
    {"status": MemoryReviewStatus.CONFLICT}, {"related_memory_ids": (uuid4(),)},
    {"status": MemoryReviewStatus.REVIEW_REQUIRED},
])
def test_result_invariants(changes: dict) -> None:
    with pytest.raises(ValidationError):
        MemoryReviewResult(**{"candidate_id": uuid4(), "status": MemoryReviewStatus.NEW,
                              "reason_code": "no_exact_match", **changes})


def test_duplicate_related_ids_rejected() -> None:
    memory_id = uuid4()
    with pytest.raises(ValidationError):
        MemoryReviewResult(candidate_id=uuid4(), status=MemoryReviewStatus.DUPLICATE,
                           reason_code="exact_active_duplicate", related_memory_ids=(memory_id, memory_id))


def test_malformed_candidate_is_controlled() -> None:
    with pytest.raises(MemoryExtractionError):
        MemoryReviewManager(CandidateValidator(), MemoryComparator()).review(None, [], [])
