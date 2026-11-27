"""Exact normalization is not semantic equivalence or contradiction detection."""

import unicodedata
from uuid import uuid4

import pytest

from memory.memory_comparator import MemoryComparator
from shared.enums import MemoryCategory, MemoryReviewStatus
from shared.exceptions import MemoryExtractionError
from shared.schemas import MemoryCandidate, MemoryRecord


def candidate(content: str) -> MemoryCandidate:
    return MemoryCandidate(category=MemoryCategory.PREFERENCE, content=content,
                           evidence=content, source_message_ids=(uuid4(),))


@pytest.mark.parametrize("text", [
    "Người dùng thích violin.", "người dùng thích violin.",
    "  người dùng  thích\nviolin.  ", unicodedata.normalize("NFD", "Người dùng thích violin."),
])
def test_normalized_duplicates(text: str) -> None:
    proposed = candidate("Người dùng thích violin.")
    record = MemoryRecord(category="preference", content=text)
    result = MemoryComparator().compare(proposed, [record])
    assert result.status == MemoryReviewStatus.DUPLICATE
    assert result.reason_code == "exact_active_duplicate"
    assert result.related_memory_ids == (record.id,)


@pytest.mark.parametrize("text", [
    "Người dùng không thích violin.", "Trước đây người dùng thích violin.",
    "Người dùng thích violin?", "Tôi đang học đàn violin.",
])
def test_no_semantic_duplicate_or_contradiction(text: str) -> None:
    result = MemoryComparator().compare(candidate("Người dùng thích violin."), [
        MemoryRecord(category="preference", content=text),
    ])
    assert result.status == MemoryReviewStatus.NEW


def test_inactive_and_category_difference() -> None:
    proposed = candidate("Synthetic")
    inactive = MemoryRecord(category="preference", content="Synthetic", is_active=False)
    assert MemoryComparator().compare(proposed, [inactive]).status == MemoryReviewStatus.NEW
    other = MemoryRecord(category="fact", content="Synthetic")
    result = MemoryComparator().compare(proposed, [other])
    assert result.status == MemoryReviewStatus.REVIEW_REQUIRED
    assert result.reason_code == "category_mismatch"
    assert result.related_memory_ids == (other.id,)


def test_multiple_duplicates_and_empty() -> None:
    proposed = candidate("Synthetic")
    records = [MemoryRecord(category="preference", content="Synthetic") for _ in range(2)]
    assert MemoryComparator().compare(proposed, records).related_memory_ids == tuple(r.id for r in records)
    assert MemoryComparator().compare(proposed, []).status == MemoryReviewStatus.NEW


def test_same_source_different_wording_is_ambiguous() -> None:
    proposed = candidate("Tôi học violin.")
    record = MemoryRecord(category="preference", content="Tôi đang học đàn violin.",
                          source_message_id=proposed.source_message_ids[0])
    result = MemoryComparator().compare(proposed, [record])
    assert result.status == MemoryReviewStatus.REVIEW_REQUIRED
    assert result.reason_code == "same_source_different_text"


def test_malformed_records_controlled() -> None:
    with pytest.raises(MemoryExtractionError):
        MemoryComparator().compare(candidate("Synthetic"), [object()])
