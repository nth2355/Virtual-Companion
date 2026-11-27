"""Conservative syntactic grounding, not semantic entailment or a privacy classifier."""

import json
from typing import Any, Sequence

from shared.exceptions import MemoryExtractionError
from shared.schemas import MemoryCandidate, Message
from memory.candidate_validator import grounding_issue


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def parse_candidates(
    output: str, messages: Sequence[Message], *, max_candidates: int = 5,
) -> list[MemoryCandidate]:
    """Reject the whole result on invalid data; deduplicate identical proposals.

    Every cited ID must identify a user message containing the exact evidence.
    This does not prove that content follows from evidence or is safe to retain.
    """
    try:
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError("Invalid candidate limit.")
        if not isinstance(output, str):
            raise ValueError("Expected JSON text.")
        records = json.loads(output, object_pairs_hook=_unique_object)
        if not isinstance(records, list) or len(records) > max_candidates:
            raise ValueError("Expected a bounded JSON array.")
        if len({m.id for m in messages}) != len(messages):
            raise ValueError("Ambiguous input IDs.")
        result: list[MemoryCandidate] = []
        seen: set[tuple] = set()
        for record in records:
            if not isinstance(record, dict) or set(record) != {
                "category", "content", "source_message_ids", "evidence",
            }:
                raise ValueError("Invalid candidate structure.")
            candidate = MemoryCandidate.model_validate_json(json.dumps(record, allow_nan=False))
            if grounding_issue(candidate, messages) is not None:
                raise ValueError("Evidence is not grounded in every cited user source.")
            key = (candidate.category, candidate.content, frozenset(candidate.source_message_ids), candidate.evidence)
            if key not in seen:
                seen.add(key)
                result.append(candidate)
        return result
    except Exception as exc:
        raise MemoryExtractionError("Invalid or unsupported memory candidate output.") from exc
