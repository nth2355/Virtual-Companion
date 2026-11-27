"""Fail-closed output validation and conservative exact-quote grounding."""

import json
from uuid import uuid4

import pytest

from memory.candidate_parser import parse_candidates
from shared.exceptions import MemoryExtractionError
from shared.schemas import Message


def record(message: Message) -> dict:
    return {"category": "preference", "content": "Likes chess",
            "source_message_ids": [str(message.id)], "evidence": "I like chess"}


def test_valid_multiple_and_deduplicate() -> None:
    user = Message(role="user", content="I like chess and I like reading")
    first = record(user)
    second = {**first, "content": "Likes reading", "evidence": "I like reading"}
    result = parse_candidates(json.dumps([first, first, second]), [user])
    assert len(result) == 2
    assert result[0].source_message_ids == (user.id,)
    assert parse_candidates("[]", [user]) == []


@pytest.mark.parametrize("output", ["not json", "```json\n[]\n```", "{}", "null", "[1]",
                                      '[{"category":"fact","category":"goal"}]'])
def test_bad_json_or_structure(output: str) -> None:
    with pytest.raises(MemoryExtractionError) as captured:
        parse_candidates(output, [])
    assert captured.value.__cause__ is not None


@pytest.mark.parametrize("change", [
    {"source_message_ids": [str(uuid4())]}, {"evidence": "fabricated"},
    {"category": "unknown"}, {"status": "pending"}, {"content": " "},
])
def test_invalid_records(change: dict) -> None:
    user = Message(role="user", content="I like chess")
    with pytest.raises(MemoryExtractionError):
        parse_candidates(json.dumps([{**record(user), **change}]), [user])


def test_assistant_and_mixed_sources_rejected() -> None:
    user = Message(role="user", content="I like chess")
    assistant = Message(role="assistant", content="I like chess")
    for sources in ([str(assistant.id)], [str(user.id), str(assistant.id)]):
        with pytest.raises(MemoryExtractionError):
            parse_candidates(json.dumps([{**record(user), "source_message_ids": sources}]), [user, assistant])


def test_limit_and_all_sources_grounded() -> None:
    user = Message(role="user", content="I like chess")
    other = Message(role="user", content="Different text")
    with pytest.raises(MemoryExtractionError):
        parse_candidates(json.dumps([record(user), record(user)]), [user], max_candidates=1)
    with pytest.raises(MemoryExtractionError):
        parse_candidates(json.dumps([{**record(user), "source_message_ids": [str(user.id), str(other.id)]}]), [user, other])
