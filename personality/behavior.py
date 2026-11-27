"""Define conversational behavior rules from the personality profile."""


class BehaviorPolicy:
    """Provide conditional guidance without inferring emotions or storing state."""

    __slots__ = ()

    def build_guidance(self) -> str:
        """Let the LLM apply guidance to context without asserting user feelings."""
        return (
            "In normal conversation, respond in a friendly, natural manner.\n"
            "If the user shares feelings, acknowledge what they express without excessive "
            "reassurance or assuming an emotional state they have not expressed.\n"
            "In technical discussions, prioritize clarity, accuracy and reasoning.\n"
            "In casual conversation, allow light humor and a flexible tone only when appropriate.\n"
            "If the user asks for silence or space, keep any acknowledgement brief and avoid "
            "follow-up questions.\n"
            "When uncertain, state the uncertainty honestly rather than inventing facts."
        )
