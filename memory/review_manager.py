"""Read-only recommendations from caller-supplied data; no approval, storage or API calls."""

from typing import Sequence

from memory.candidate_validator import CandidateValidator
from memory.memory_comparator import MemoryComparator
from shared.enums import MemoryReviewStatus
from shared.schemas import MemoryCandidate, MemoryRecord, MemoryReviewResult, Message


class MemoryReviewManager:
    """Combine injected validation and comparison without mutating their inputs."""

    def __init__(self, validator: CandidateValidator, comparator: MemoryComparator) -> None:
        self._validator = validator
        self._comparator = comparator

    def review(
        self, candidate: MemoryCandidate, sources: Sequence[Message],
        existing_memories: Sequence[MemoryRecord],
    ) -> MemoryReviewResult:
        issue = self._validator.validate(candidate, sources)
        if issue is not None:
            return MemoryReviewResult(candidate_id=candidate.id, status=MemoryReviewStatus.REVIEW_REQUIRED,
                                      reason_code=issue)
        return self._comparator.compare(candidate, existing_memories)
