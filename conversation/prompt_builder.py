"""Build prompts from conversation context and personality settings."""

from shared.enums import MessageRole
from shared.exceptions import ConversationError
from shared.schemas import Message
from personality.profile import PersonalityProfile
from personality.behavior import BehaviorPolicy


class PromptBuilder:
    """Build a replaceable provider-independent base instruction."""

    def __init__(
        self, base_instruction: str = "You are a helpful AI conversational companion.",
        *, personality_profile: PersonalityProfile | None = None,
        behavior_policy: BehaviorPolicy | None = None,
    ) -> None:
        if not isinstance(base_instruction, str) or not base_instruction.strip():
            raise ConversationError("Base instruction must be non-empty text.")
        self._base_instruction = base_instruction
        self._profile = personality_profile
        self._policy = behavior_policy if behavior_policy is not None else (
            BehaviorPolicy() if personality_profile is not None else None
        )

    def build(self) -> Message:
        """Return a fresh system message containing only configured instructions."""
        sections = [self._base_instruction]
        if self._profile is not None:
            profile = self._profile
            identity = "Portray an entirely fictional AI companion."
            if profile.display_name is not None:
                identity += f" Display name: {profile.display_name}."
            sections.append("\n".join([
                "Personality (boundaries take precedence over conflicting style guidance):",
                identity,
                "Core traits: " + "; ".join(dict.fromkeys(profile.core_traits)),
                "Core values: " + "; ".join(dict.fromkeys(profile.core_values)),
                "Communication style: " + profile.communication_style,
                "Boundaries:\n" + "\n".join(dict.fromkeys(profile.boundaries)),
            ]))
        if self._policy is not None:
            sections.append(self._policy.build_guidance())
        return Message(role=MessageRole.SYSTEM, content="\n\n".join(dict.fromkeys(sections)))
