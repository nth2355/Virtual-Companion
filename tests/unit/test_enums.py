"""Verify enum membership and string serialization."""

import json
from enum import Enum

import pytest

from shared.enums import CompanionState, MessageRole


def test_memory_categories_json() -> None:
    from shared.enums import MemoryCategory
    assert {item.name: item.value for item in MemoryCategory} == {
        "FACT": "fact", "PREFERENCE": "preference",
        "INTERACTION_PREFERENCE": "interaction_preference", "EVENT": "event", "GOAL": "goal",
    }
    assert issubclass(MemoryCategory, str)
    assert json.loads(json.dumps(list(MemoryCategory))) == [item.value for item in MemoryCategory]


@pytest.mark.parametrize(
    ("enum_type", "expected"),
    [
        (CompanionState, {
            "IDLE": "idle",
            "LISTENING": "listening",
            "PROCESSING": "processing",
            "SPEAKING": "speaking",
            "ERROR": "error",
        }),
        (MessageRole, {
            "SYSTEM": "system",
            "USER": "user",
            "ASSISTANT": "assistant",
        }),
    ],
)
def test_enum_members_and_json(
    enum_type: type[Enum], expected: dict[str, str]
) -> None:
    assert issubclass(enum_type, str)
    assert enum_type.__members__.keys() == expected.keys()
    assert {member.name: member.value for member in enum_type} == expected
    for name, value in expected.items():
        member = enum_type[name]
        assert member == value
        assert json.loads(json.dumps(member)) == value
        assert enum_type(value) is member
