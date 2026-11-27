"""Strict proposal schema tests."""

import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from shared.schemas import MemoryCandidate


def data() -> dict:
    return {"category": "preference", "content": "  Likes chess  ",
            "source_message_ids": [str(uuid4())], "evidence": "  I like chess  "}


def test_valid_immutable_candidate() -> None:
    candidate = MemoryCandidate.model_validate_json(json.dumps(data()))
    assert candidate.content == "Likes chess"
    assert candidate.evidence == "I like chess"
    assert candidate.status == "pending"
    assert isinstance(candidate.source_message_ids, tuple)
    assert MemoryCandidate.model_validate_json(candidate.model_dump_json()) == candidate
    with pytest.raises(ValidationError):
        candidate.status = "approved"


@pytest.mark.parametrize("change", [
    {"category": "invalid"}, {"content": " "}, {"evidence": "\n"},
    {"source_message_ids": []}, {"source_message_ids": ["invalid"]},
    {"content": 123}, {"evidence": True}, {"status": "approved"}, {"extra": "field"},
])
def test_invalid_candidate(change: dict) -> None:
    with pytest.raises(ValidationError):
        MemoryCandidate.model_validate_json(json.dumps({**data(), **change}))


def test_missing_source_ids() -> None:
    record = data()
    del record["source_message_ids"]
    with pytest.raises(ValidationError):
        MemoryCandidate.model_validate_json(json.dumps(record))
