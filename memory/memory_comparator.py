"""Exact textual comparison only. No validated contradiction rule exists here."""

from typing import Sequence
import unicodedata

from shared.enums import MemoryReviewStatus
from shared.exceptions import MemoryExtractionError
from shared.schemas import MemoryCandidate, MemoryRecord, MemoryReviewResult


def normalize_memory_text(text: str) -> str:
    """NFC, whitespace collapse and casefold; preserve punctuation, negation and time."""
    return unicodedata.normalize("NFC", " ".join(unicodedata.normalize("NFC", text).split()).casefold())


class MemoryComparator:
    """Compare supplied active records without fetching or changing any storage.

    Exact text in another category or different text citing the same source is
    explicitly ambiguous. Word overlap alone is never a conflict signal. NEW
    means no recognized issue, not semantic novelty or approval. CONFLICT is unused.
    """

    def compare(self, candidate: MemoryCandidate, memories: Sequence[MemoryRecord]) -> MemoryReviewResult:
        try:
            checked = MemoryCandidate.model_validate(candidate.model_dump(warnings=False))
            records = [MemoryRecord.model_validate(record.model_dump(warnings=False)) for record in memories]
            if len({record.id for record in records}) != len(records):
                raise ValueError("Ambiguous existing memory IDs.")
            active = [record for record in records if record.is_active]
            content = normalize_memory_text(checked.content)
            exact = [record for record in active if normalize_memory_text(record.content) == content]
            duplicates = tuple(record.id for record in exact if record.category == checked.category)
            if duplicates:
                return MemoryReviewResult(candidate_id=checked.id, status=MemoryReviewStatus.DUPLICATE,
                                          reason_code="exact_active_duplicate", related_memory_ids=duplicates)
            if exact:
                return MemoryReviewResult(candidate_id=checked.id, status=MemoryReviewStatus.REVIEW_REQUIRED,
                                          reason_code="category_mismatch", related_memory_ids=tuple(r.id for r in exact))
            same_source = tuple(r.id for r in active if r.source_message_id in checked.source_message_ids)
            if same_source:
                return MemoryReviewResult(candidate_id=checked.id, status=MemoryReviewStatus.REVIEW_REQUIRED,
                                          reason_code="same_source_different_text", related_memory_ids=same_source)
            return MemoryReviewResult(candidate_id=checked.id, status=MemoryReviewStatus.NEW,
                                      reason_code="no_exact_match")
        except Exception as exc:
            raise MemoryExtractionError("Invalid memory comparison input.") from exc
