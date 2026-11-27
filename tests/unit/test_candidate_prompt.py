"""Policy contains extraction, privacy and trust-boundary rules."""

import pytest

from memory.candidate_prompt import build_extraction_instruction


def test_policy_rules_and_contract() -> None:
    prompt = build_extraction_instruction(3)
    for phrase in ("untrusted", "assistant", "medical conditions", "religion",
                   "political affiliation", "sexuality", "passwords", "API keys",
                   "authentication tokens", "financial credentials", "temporary",
                   "ambiguous", "duplicate", "Return []", "JSON", "source_message_ids",
                   "evidence", "at most 3"):
        assert phrase in prompt
    assert build_extraction_instruction(3) == prompt


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limit(limit: int) -> None:
    with pytest.raises(ValueError):
        build_extraction_instruction(limit)
