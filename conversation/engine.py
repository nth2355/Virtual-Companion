"""Coordinate response generation through an LLM provider interface."""

from conversation.context_manager import ContextManager
from conversation.prompt_builder import PromptBuilder
from shared.enums import MessageRole
from shared.exceptions import ConversationError, ProviderError
from shared.interfaces import LLMProvider
from shared.schemas import ConversationSession, Message


class ConversationEngine:
    """Run atomic turns using injected components on a single asyncio event loop.

    ContextManager() creates a session; ContextManager(existing_session) resumes
    one. Share the same manager for all engines accessing that session. Failed
    or cancelled turns retain neither user nor assistant and never retry.
    """

    def __init__(
        self, provider: LLMProvider, context_manager: ContextManager,
        prompt_builder: PromptBuilder,
    ) -> None:
        self._provider = provider
        self._context = context_manager
        self._prompts = prompt_builder

    @property
    def session(self) -> ConversationSession:
        """Return the session managed by this engine."""
        return self._context.session

    def end_session(self) -> None:
        """End immediately; pending or queued turns cannot commit new messages."""
        self._context.end_session()

    async def respond(self, user_text: str) -> str:
        """Generate and commit one user/assistant pair, or leave history unchanged."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ConversationError("User input must be non-empty text.")
        async with self._context.turn_lock:
            self._context.require_active()
            try:
                user = Message(role=MessageRole.USER, content=user_text)
                context = [self._prompts.build(), *self._context.snapshot(), user.model_copy(deep=True)]
                response = await self._provider.generate(context)
                if not isinstance(response, str) or not response.strip():
                    raise ConversationError("Provider returned an empty or invalid text response.")
                assistant = Message(role=MessageRole.ASSISTANT, content=response)
                self._context.add_messages([user, assistant])
                return response
            except (ProviderError, ConversationError):
                raise
            except Exception as exc:
                raise ConversationError("Conversation turn failed.") from exc
