"""Structural and exact-quote checks; neither entailment nor exhaustive privacy detection."""

import re
from typing import Sequence

from shared.enums import MessageRole
from shared.exceptions import MemoryExtractionError
from shared.schemas import MemoryCandidate, MemoryReviewReason, Message


def grounding_issue(
    candidate: MemoryCandidate, messages: Sequence[Message],
) -> MemoryReviewReason | None:
    """Reuse the parser's conservative requirement: evidence in every cited USER source."""
    if len({message.id for message in messages}) != len(messages):
        raise ValueError("Ambiguous input message IDs.")
    sources = {message.id: message for message in messages}
    if any(source not in sources for source in candidate.source_message_ids):
        return "unknown_source"
    if any(sources[source].role != MessageRole.USER for source in candidate.source_message_ids):
        return "non_user_source"
    if any(candidate.evidence not in sources[source].content for source in candidate.source_message_ids):
        return "evidence_mismatch"
    return None


class CandidateValidator:
    """Revalidate input and flag narrow privacy signals, without claiming data is safe.

    Credential assignment labels and email-shaped text are review signals only.
    They neither identify an actual secret nor infer sensitive attributes. Other
    private information may be missed; every result requires human review.
    """

    def validate(
        self, candidate: MemoryCandidate, messages: Sequence[Message],
    ) -> MemoryReviewReason | None:
        try:
            checked = MemoryCandidate.model_validate(candidate.model_dump(warnings=False))
            sources = [Message.model_validate(message.model_dump(warnings=False)) for message in messages]
            issue = grounding_issue(checked, sources)
            if issue is not None:
                return issue
            text = checked.content + "\n" + checked.evidence
            if re.search(
                r"(?i)(?:\b(?:password|api[_ -]?key|token|mật khẩu|mã pin)\s*[:=])"
                r"|(?:[^\s@]+@[^\s@]+\.[^\s@]+)", text,
            ):
                return "privacy_signal"
            # Any rewriting of the quote needs a semantic judgment we cannot make.
            if checked.content != checked.evidence:
                return "semantic_support_unverified"
            return None
        except Exception as exc:
            raise MemoryExtractionError("Invalid memory review input.") from exc
