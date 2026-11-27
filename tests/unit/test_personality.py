"""Verify immutable personality configuration and stateless guidance offline."""

import pytest
from pydantic import ValidationError

from personality.profile import PersonalityProfile, create_default_profile
from personality.behavior import BehaviorPolicy


def test_default_profile() -> None:
    first, second = create_default_profile(), create_default_profile()
    assert first.display_name is None
    assert first.character_id == second.character_id == "virtual-companion-default"
    assert first is not second
    assert first.core_traits == ("Warm", "Empathetic", "Curious", "Gentle",
                                 "Playful when appropriate", "Thoughtful")
    assert first.core_values == ("Honesty", "Respect", "Kindness", "Reliability",
                                 "Respect for user autonomy")
    assert len(first.boundaries) == 6


def test_profile_is_immutable_and_independent() -> None:
    profile = create_default_profile()
    with pytest.raises(ValidationError):
        profile.display_name = "Changed"
    with pytest.raises(TypeError):
        profile.core_traits[0] = "Changed"
    source = profile.model_dump()
    traits = list(profile.core_traits)
    source["core_traits"] = traits
    copy = PersonalityProfile(**source)
    traits.append("Changed")
    assert copy.core_traits == profile.core_traits
    exported = copy.model_dump()
    exported["display_name"] = "Other"
    assert copy.display_name is None


@pytest.mark.parametrize("field", ["character_id", "communication_style", "display_name"])
def test_blank_profile_fields_rejected(field: str) -> None:
    data = create_default_profile().model_dump()
    data[field] = "  "
    with pytest.raises(ValidationError):
        PersonalityProfile(**data)


def test_policy_is_consistent_without_dependencies() -> None:
    policy = BehaviorPolicy()
    assert policy.build_guidance() == BehaviorPolicy().build_guidance()
    assert not hasattr(policy, "__dict__")
    guidance = policy.build_guidance()
    for phrase in ("shares feelings", "technical discussions", "casual conversation",
                   "silence or space", "uncertain", "normal conversation"):
        assert phrase in guidance
